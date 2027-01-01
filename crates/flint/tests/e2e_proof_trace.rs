//! End-to-end tests for:
//! 1. Independently checkable `omega` proof traces (`--emit-proof-trace`) + standalone zero-dep
//!    `flint-check-proof` checker across EVERY verified file in Flint.
//! 2. Positive + negative tamper mutation suite verifying `flint-check-proof` rejects tampered
//!    Farkas multipliers, dropped premises, flipped bounds, invalid GCD cuts, invalid integer
//!    splits, out-of-range `forall` witnesses, forged `case_or`, and non-fresh Skolems.
//! 3. Upgrade 2 ergonomics in verified functions: nested pure calls (`f(g(x))`, short-circuit
//!    `if a && g(x)`), `inout` cursor helpers, and verified `struct` + `impl` `self`/`inout self`
//!    cursor-advancing parsers — compiled, run live, proved, AND verified by `flint-check-proof`.

#[path = "common/trace.rs"]
mod trace;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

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
        "flint_proof_trace_{tag}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn emit_and_check_file_opts(fl_path: &Path, allow_unbound_fn: bool) -> (String, String) {
    let tmp = unique_tmp_dir("emit");
    let trace_path = tmp.join("trace.json");
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "explain",
            "--proof",
            "--emit-proof-trace",
            trace_path.to_str().unwrap(),
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof");
    assert!(
        out.status.success(),
        "flint explain --proof failed on {}:\nstdout:\n{}\nstderr:\n{}",
        fl_path.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let trace_json = trace::expand(&std::fs::read_to_string(&trace_path).expect("read trace json"));
    let mut cmd = Command::new(check_proof_bin());
    cmd.args([trace_path.to_str().unwrap(), "--source", fl_path.to_str().unwrap()]);
    if allow_unbound_fn {
        cmd.arg("--allow-unbound-fn");
    }
    let chk = cmd.output().expect("spawn flint-check-proof");
    let chk_out = String::from_utf8_lossy(&chk.stdout).to_string();
    let chk_err = String::from_utf8_lossy(&chk.stderr).to_string();
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        chk.status.success(),
        "flint-check-proof --source REJECTED valid trace for {}:\nstdout:\n{chk_out}\nstderr:\n{chk_err}",
        fl_path.display()
    );
    assert!(
        chk_out.contains("TCB: flint-check-proof"),
        "expected transparent TCB summary in checker output:\n{chk_out}"
    );
    (trace_json, chk_out)
}

fn emit_and_check_file(fl_path: &Path) -> (String, String) {
    emit_and_check_file_opts(fl_path, false)
}

fn run_checker_on_json_with_source(json: &str, src_fl: Option<&Path>) -> (bool, String) {
    let tmp = unique_tmp_dir("tamper");
    let trace_path = tmp.join("tampered.json");
    std::fs::write(&trace_path, json).unwrap();
    let mut cmd = Command::new(check_proof_bin());
    cmd.arg(&trace_path);
    if let Some(sp) = src_fl {
        cmd.args(["--source", sp.to_str().unwrap()]);
    }
    let out = cmd.output().expect("spawn flint-check-proof");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&tmp);
    (out.status.success(), combined)
}

fn run_checker_on_json(json: &str) -> (bool, String) {
    run_checker_on_json_with_source(json, None)
}

#[test]
#[ignore = "slow: re-proves and independently checks all ~40 Flint proof files (run with -- --include-ignored)"]
fn all_existing_flint_proofs_verified_by_standalone_checker() {
    let root = workspace_root();
    // Order heaviest files first so work-stealing finishes with minimal tail latency.
    let strict_files = [
        "examples/verified_ebpf_verifier.fl",
        "examples/verified_speculative_decoding.fl",
        "examples/verified_ring_allreduce.fl",
        "packages/verified_weights/proofs.fl",
        "examples/verified_binary_search_varint.fl",
        "examples/verified_paged_kv.fl",
        "examples/verified_simd_kernels.fl",
        "examples/verified_bpe_tokenizer.fl",
        "examples/verified_safetensors_validator.fl",
        "examples/verified_algorithms.fl",
        "examples/fscan.fl",
        "std/utf8.fl",
        "std/sort.fl",
        "std/collections/btree.fl",
        "std/collections/bplustree.fl",
        "std/collections/heap.fl",
        "std/collections/deque.fl",
        "std/collections/hashmap.fl",
    ];
    let next = AtomicUsize::new(0);
    let workers = 4usize.min(strict_files.len());
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let root_ref = &root;
            let files_ref = &strict_files;
            let next_ref = &next;
            handles.push(s.spawn(move || loop {
                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                if i >= files_ref.len() {
                    break;
                }
                let rel = files_ref[i];
                let (_json, out) = emit_and_check_file_opts(&root_ref.join(rel), false);
                assert!(
                    out.starts_with("OK (source-bound): verified "),
                    "expected strict source-bound OK for {rel}: {out}"
                );
            }));
        }
        for h in handles {
            h.join().expect("proof trace worker panicked");
        }
    });
}

#[test]
fn standalone_checker_rejects_tampered_traces() {
    let tmp = unique_tmp_dir("src");
    // 1. Simple LIA Farkas + GCD cut + forall instantiation + Skolem + case_or suite
    let src_fl = tmp.join("tamper_suite.fl");
    std::fs::write(
        &src_fl,
        r#"
theorem farkas_simple(a: u64, b: u64)
  requires a <= 10
  requires b <= 20
  ensures a + b <= 30
{ omega }

theorem gcd_cut_parity(x: u64)
  requires 2 * x <= 7
  ensures x <= 3
{ omega }

theorem eq_gcd_parity(x: u64)
  ensures 2 * x != 7
{ omega }

theorem forall_inst_witness(xs: Slice<u8>, i: usize)
  requires i < xs.len
  requires forall k in 0..xs.len: xs[k] <= 127
  ensures xs[i] <= 127
{ omega }

theorem case_or_split(x: u64)
  requires x == 1 || x == 2
  ensures x <= 2
{ omega }

theorem skolem_forall(xs: Slice<u8>)
  requires forall k in 0..xs.len: xs[k] < 100
  ensures forall j in 0..xs.len: xs[j] < 200
{ omega }

theorem int_split_example(x: u64, y: u64)
  requires x <= 1
  requires y <= 1
  ensures 3 * x + 2 * y != 1
{ omega }
"#,
    )
    .unwrap();

    let (valid_json, _) = emit_and_check_file(&src_fl);
    let (ok, msg) = run_checker_on_json(&valid_json);
    assert!(ok, "valid trace failed: {msg}");

    // Tamper 1: flip a Farkas multiplier to negative (`"1"` -> `"-1"`)
    assert!(valid_json.contains("\"k\":\"farkas\",\"terms\":["));
    let t_neg_mult = valid_json.replacen(",\"1\"]", ",\"-1\"]", 1);
    let (ok, msg) = run_checker_on_json(&t_neg_mult);
    assert!(!ok, "tampered negative multiplier should fail: {msg}");

    // Tamper 2: increment a Farkas multiplier (`"1"` -> `"2"`)
    let t_bad_mult = valid_json.replacen(",\"1\"]", ",\"2\"]", 1);
    let (ok, msg) = run_checker_on_json(&t_bad_mult);
    assert!(!ok, "tampered multiplier value should fail: {msg}");

    // Tamper 3: zero out a Farkas multiplier (`"1"` -> `"0"`)
    let t_zero_mult = valid_json.replacen(",\"1\"]", ",\"0\"]", 1);
    let (ok, msg) = run_checker_on_json(&t_zero_mult);
    assert!(!ok, "zeroed multiplier should fail: {msg}");

    // Tamper 4: drop a premise (`a <= 10` -> `{"k":"T"}`)
    let t_drop_prem = valid_json.replacen("{\"k\":\"le\",\"a\":{\"k\":\"var\",\"n\":\"a\"},\"b\":{\"k\":\"int\",\"v\":\"10\"}}", "{\"k\":\"T\"}", 1);
    assert_ne!(t_drop_prem, valid_json);
    let (ok, msg) = run_checker_on_json(&t_drop_prem);
    assert!(!ok, "dropped premise should fail: {msg}");

    // Tamper 5: flip a goal bound (`30` -> `29`)
    let t_flip_bound = valid_json.replacen("\"v\":\"30\"", "\"v\":\"29\"", 1);
    assert_ne!(t_flip_bound, valid_json);
    let (ok, msg) = run_checker_on_json(&t_flip_bound);
    assert!(!ok, "flipped goal bound should fail: {msg}");

    // Tamper 6: tamper with `cut_step` / `eq_gcd` divisor `g` (`"g":"2"` -> `"g":"3"` and `"g":"1"`)
    assert!(
        valid_json.contains("\"g\":\"2\""),
        "expected cut_step/eq_gcd with g=2 in trace"
    );
    let t_bad_g3 = valid_json.replacen("\"g\":\"2\"", "\"g\":\"3\"", 1);
    let (ok, msg) = run_checker_on_json(&t_bad_g3);
    assert!(!ok, "non-dividing GCD cut divisor should fail: {msg}");
    let t_bad_g1 = valid_json.replacen("\"g\":\"2\"", "\"g\":\"1\"", 1);
    let (ok, msg) = run_checker_on_json(&t_bad_g1);
    assert!(!ok, "trivial g=1 divisor should fail: {msg}");

    // Tamper 7: tamper with `ForallInst` witness (`"w":{"k":"var","n":"i"}` -> `"w":{"k":"int","v":"999999"}`)
    assert!(
        valid_json.contains("\"k\":\"finst\""),
        "expected finst node in trace"
    );
    let t_bad_w = valid_json.replacen(
        "\"w\":{\"k\":\"var\",\"n\":\"i\"}",
        "\"w\":{\"k\":\"int\",\"v\":\"999999\"}",
        1,
    );
    assert_ne!(t_bad_w, valid_json);
    let (ok, msg) = run_checker_on_json(&t_bad_w);
    assert!(!ok, "out-of-range forall witness should fail: {msg}");

    // Tamper 8: tamper with `intro_forall` Skolem name to reuse existing variable `"xs"` (non-fresh)
    assert!(
        valid_json.contains("\"k\":\"intro_forall\""),
        "expected intro_forall node in trace"
    );
    let t_bad_sk = valid_json.replacen("\"sk\":\"j__sk_1\"", "\"sk\":\"xs\"", 1);
    assert_ne!(t_bad_sk, valid_json);
    let (ok, msg) = run_checker_on_json(&t_bad_sk);
    assert!(!ok, "non-fresh skolem variable should fail: {msg}");

    // Tamper 9: tamper with `CaseOr` by replacing its `or_formula` with a forged Or not in hyps
    assert!(
        valid_json.contains("\"k\":\"case_or\""),
        "expected case_or node in trace"
    );
    let t_bad_or = valid_json.replacen(
        "\"k\":\"case_or\",\"ax\":[],\"f\":{\"k\":\"or\"",
        "\"k\":\"case_or\",\"ax\":[],\"f\":{\"k\":\"and\"",
        1,
    );
    assert_ne!(t_bad_or, valid_json);
    let (ok, msg) = run_checker_on_json(&t_bad_or);
    assert!(!ok, "forged case_or formula should fail: {msg}");

    // Tamper 10: corrupt JSON format version
    let t_bad_fmt = valid_json.replacen("flint-proof-trace-v2", "flint-proof-trace-v99", 1);
    assert_ne!(t_bad_fmt, valid_json);
    let (ok, msg) = run_checker_on_json(&t_bad_fmt);
    assert!(!ok, "unknown format version should fail: {msg}");

    // Tamper 11: if int_split was emitted, shrink its [lo, hi] range (must fail)
    if valid_json.contains("\"k\":\"int_split\"") {
        let t_bad_split = valid_json.replacen("\"hi\":\"1\"", "\"hi\":\"0\"", 1);
        assert_ne!(t_bad_split, valid_json);
        let (ok, msg) = run_checker_on_json(&t_bad_split);
        assert!(!ok, "shrunk int_split range should fail: {msg}");
    }

    // Tamper 12: corrupt a Farkas premise index (`[0,"1"]` -> `[999,"1"]`, and swap valid premise index)
    let t_oob_idx = valid_json.replacen("[[", "[[999,\"1\"],[", 1);
    let (ok, msg) = run_checker_on_json(&t_oob_idx);
    assert!(!ok, "out-of-bounds premise index should fail: {msg}");
    let t_swap_idx = valid_json.replacen("\"terms\":[[4,", "\"terms\":[[0,", 1);
    if t_swap_idx != valid_json {
        let (ok, msg) = run_checker_on_json(&t_swap_idx);
        assert!(!ok, "corrupted premise index should fail: {msg}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn adversarial_variable_capture_and_freshness_rejected() {
    // 1. Exact `cap.json` variable-capture exploit:
    //    Hypotheses: `forall x in 0..2: forall y in 0..100: x < 2`, `0 <= y`, `y < 2`.
    //    Goal: `p == q` (false!).
    //    Exploit attempts `finst(x := y)` without alpha-renaming inner `y` to get
    //    `forall y in 0..100: y < 2`, then `finst(y := 5)` to get `5 < 2` -> `farkas` false!
    //    With capture-avoiding `Formula::subst`, inner `y` is renamed to `y__a`, so
    //    `finst(y__a := 5)` yields `y < 2` (consistent!) and the forged proof MUST be rejected.
    let cap_json = r#"{
      "format": "flint-proof-trace-v1",
      "kernel": "flint-vcg-omega-v5",
      "compiler": "forged",
      "source": "cap.fl",
      "vcs": [{
        "kind": "theorem",
        "item": "any_two_numbers_are_equal",
        "obligation": "goal",
        "arr_bounds": {},
        "hyps": [
          {"k":"forall","v":"x","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"2"},
           "body":{"k":"forall","v":"y","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"100"},
                   "body":{"k":"lt","a":{"k":"var","n":"x"},"b":{"k":"int","v":"2"}}}},
          {"k":"ge","a":{"k":"var","n":"y"},"b":{"k":"int","v":"0"}},
          {"k":"lt","a":{"k":"var","n":"y"},"b":{"k":"int","v":"2"}}
        ],
        "goal": {"k":"eq","a":{"k":"var","n":"p"},"b":{"k":"var","n":"q"}},
        "proof": {
          "k": "refute",
          "tree": {
            "k": "finst",
            "ax": [],
            "f": {"k":"forall","v":"x","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"2"},
                  "body":{"k":"forall","v":"y","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"100"},
                          "body":{"k":"lt","a":{"k":"var","n":"x"},"b":{"k":"int","v":"2"}}}},
            "w": {"k":"var","n":"y"},
            "lo_p": {"k":"farkas","terms":[[0,"1"],[2,"1"]]},
            "hi_p": {"k":"farkas","terms":[[1,"1"],[2,"1"]]},
            "sub": {
              "k": "finst",
              "ax": [],
              "f": {"k":"forall","v":"y","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"100"},
                    "body":{"k":"lt","a":{"k":"var","n":"y"},"b":{"k":"int","v":"2"}}},
              "w": {"k":"int","v":"5"},
              "lo_p": {"k":"farkas","terms":[[2,"1"]]},
              "hi_p": {"k":"farkas","terms":[[2,"1"]]},
              "sub": {
                "k": "lia",
                "ax": [],
                "p": {"k":"farkas","terms":[[2,"1"]]}
              }
            }
          }
        }
      }]
    }"#;
    let (ok, msg) = run_checker_on_json(cap_json);
    assert!(!ok, "CRITICAL: cap.json variable-capture exploit MUST be rejected!\n{msg}");

    // 2. Capture attempt even if attacker targets the alpha-renamed `y__a` binder:
    //    `forall y__a in 0..100: y < 2` instantiated at `5` gives `y < 2` (NOT `5 < 2`), so Farkas MUST fail!
    let cap_renamed_json = cap_json.replace(
        "\"f\": {\"k\":\"forall\",\"v\":\"y\",\"lo\":{\"k\":\"int\",\"v\":\"0\"},\"hi\":{\"k\":\"int\",\"v\":\"100\"},\n                    \"body\":{\"k\":\"lt\",\"a\":{\"k\":\"var\",\"n\":\"y\"},\"b\":{\"k\":\"int\",\"v\":\"2\"}}}",
        "\"f\": {\"k\":\"forall\",\"v\":\"y__a\",\"lo\":{\"k\":\"int\",\"v\":\"0\"},\"hi\":{\"k\":\"int\",\"v\":\"100\"},\"body\":{\"k\":\"lt\",\"a\":{\"k\":\"var\",\"n\":\"y\"},\"b\":{\"k\":\"int\",\"v\":\"2\"}}}",
    );
    let (ok, msg) = run_checker_on_json(&cap_renamed_json);
    assert!(!ok, "cap.json targeting y__a MUST still fail Farkas:\n{msg}");

    // 3. `skolem` clash with existing variable `y` in hypotheses MUST be rejected
    let skolem_clash_json = r#"{
      "format": "flint-proof-trace-v1",
      "kernel": "flint-vcg-omega-v5",
      "compiler": "forged",
      "source": "sk.fl",
      "vcs": [{
        "kind": "theorem",
        "item": "sk_clash",
        "obligation": "goal",
        "arr_bounds": {},
        "hyps": [
          {"k":"eq","a":{"k":"var","n":"y"},"b":{"k":"int","v":"0"}},
          {"k":"not","x":{"k":"forall","v":"k","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"10"},
                          "body":{"k":"eq","a":{"k":"var","n":"k"},"b":{"k":"int","v":"0"}}}}
        ],
        "goal": {"k":"F"},
        "proof": {
          "k": "refute",
          "tree": {
            "k": "skolem",
            "f": {"k":"forall","v":"k","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"10"},
                  "body":{"k":"eq","a":{"k":"var","n":"k"},"b":{"k":"int","v":"0"}}},
            "sk": "y",
            "sub": {
              "k": "ne_ref",
              "ax": [],
              "x": {"k":"var","n":"y"},
              "y": {"k":"int","v":"0"},
              "lt": {"k":"farkas","terms":[[0,"1"],[3,"1"]]},
              "gt": {"k":"farkas","terms":[[0,"-1"],[3,"1"]]}
            }
          }
        }
      }]
    }"#;
    let (ok, msg) = run_checker_on_json(skolem_clash_json);
    assert!(!ok, "skolem variable clash MUST be rejected:\n{msg}");

    // 4. `intro_forall` clash with existing variable `x` MUST be rejected
    let intro_clash_json = r#"{
      "format": "flint-proof-trace-v1",
      "kernel": "flint-vcg-omega-v5",
      "compiler": "forged",
      "source": "intro.fl",
      "vcs": [{
        "kind": "theorem",
        "item": "intro_clash",
        "obligation": "goal",
        "arr_bounds": {},
        "hyps": [{"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}}],
        "goal": {"k":"forall","v":"k","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"10"},
                 "body":{"k":"eq","a":{"k":"var","n":"k"},"b":{"k":"int","v":"0"}}},
        "proof": {
          "k": "intro_forall",
          "sk": "x",
          "sub": {
            "k": "refute",
            "tree": {
              "k": "ne_ref",
              "ax": [],
              "x": {"k":"var","n":"x"},
              "y": {"k":"int","v":"0"},
              "lt": {"k":"farkas","terms":[[0,"1"],[3,"1"]]},
              "gt": {"k":"farkas","terms":[[0,"-1"],[3,"1"]]}
            }
          }
        }
      }]
    }"#;
    let (ok, msg) = run_checker_on_json(intro_clash_json);
    assert!(!ok, "intro_forall variable clash MUST be rejected:\n{msg}");

    // 5. Source-level `intro x` clashing with parameter `x` MUST be rejected by `flint check --no-cache`!
    let tmp = unique_tmp_dir("intro_clash_fl");
    let bad_intro = tmp.join("bad_intro.fl");
    std::fs::write(
        &bad_intro,
        r#"
theorem bad_intro(x: u64)
  requires x == 0
  ensures forall k in 0..10: k == 0
{
  intro x
  omega
}
"#,
    )
    .unwrap();
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", "--no-cache", bad_intro.to_str().unwrap()])
        .output()
        .expect("check bad_intro");
    assert!(
        !out.status.success(),
        "source-level `intro x` clashing with parameter `x` MUST be rejected!"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn trace_completeness_and_source_binding_rejects_omissions_and_relabeling() {
    let tmp = unique_tmp_dir("srcbind");

    // 1. Empty trace (`vcs: []`) MUST ALWAYS be rejected (with or without `--source`)
    let empty_json = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v5","compiler":"x","source":"a.fl","vcs":[]}"#;
    let (ok, msg) = run_checker_on_json(empty_json);
    assert!(!ok, "empty trace vcs:[] MUST be rejected:\n{msg}");

    // 2. Build a real file with induction (`chain`), `assert`, and `by_cases`
    let chain_fl = tmp.join("chain.fl");
    std::fs::write(
        &chain_fl,
        r#"
theorem chain(a: Slice<u64>, i: usize, d: usize)
  requires i + d + 1 < a.len
  requires forall k in 0..a.len - 1: a[k] <= a[k + 1]
  ensures a[i] <= a[i + d + 1]
{
  induction d {
    omega
  } step {
    assert a[i + d + 1] <= a[i + d + 2]
    omega
  }
}

theorem cases_thm(x: u64)
  requires x <= 10
  ensures x <= 20
{
  by_cases x < 5 {
    omega
  } else {
    omega
  }
}
"#,
    )
    .unwrap();

    let (valid_json, valid_out) = emit_and_check_file(&chain_fl);
    // Verify transparent output includes theorem names, parameters, requires, ensures, and TCB!
    assert!(valid_out.contains("[theorem] chain(a: Slice<u64>, i: usize, d: usize)"), "missing signature:\n{valid_out}");
    assert!(valid_out.contains("requires:"), "missing requires:\n{valid_out}");
    assert!(valid_out.contains("ensures:"), "missing ensures:\n{valid_out}");
    assert!(valid_out.contains("TCB: flint-check-proof"), "missing TCB:\n{valid_out}");

    // 3. Drop the induction_step VC from `chain` -> `--source chain.fl` MUST REJECT!
    // Split out the `induction_step` VC cleanly by removing it from the JSON `vcs` array using python-free string slicing.
    assert!(valid_json.contains("induction_step(d->d+1)"), "expected induction_step in trace");
    // Construct a trace keeping ONLY the first VC (induction_base) by truncating at the second VC object
    let marker = "},{\"kind\":\"theorem\",\"item\":\"chain\",\"obligation\":\"goal::induction_step";
    let split_pos = valid_json.find(marker).expect("find induction_step start");
    let dropped_step_json = format!("{}{}", &valid_json[..split_pos], "}]}\n");
    let (ok, msg) = run_checker_on_json_with_source(&dropped_step_json, Some(&chain_fl));
    assert!(!ok, "trace missing induction_step MUST be rejected by --source:\n{msg}");

    // 4. Relabeled file attack: emit trace for `own.fl`, relabel `"source"` to `"mp.fl"`,
    //    and check against `--source mp.fl` -> MUST REJECT!
    let own_fl = tmp.join("own.fl");
    std::fs::write(
        &own_fl,
        r#"
theorem trivial(x: u64)
  requires x <= 5
  ensures x <= 5
{ omega }
"#,
    )
    .unwrap();
    let mp_fl = tmp.join("mp.fl");
    std::fs::write(
        &mp_fl,
        r#"
theorem real_property(x: u64)
  requires x <= 5
  ensures x <= 10
{ omega }
"#,
    )
    .unwrap();
    let (own_json, _) = emit_and_check_file(&own_fl);
    let relabeled_json = own_json.replace("own.fl", "mp.fl");
    let (ok, msg) = run_checker_on_json_with_source(&relabeled_json, Some(&mp_fl));
    assert!(!ok, "relabeled own.fl trace MUST be rejected against --source mp.fl:\n{msg}");

    // 5. Forged `arr_bounds` attack (`[0, 18446744073709551615]` -> `[0, 0]`) MUST be rejected by `--source`!
    let forged_ab = valid_json.replacen("\"18446744073709551615\"", "\"0\"", 1);
    let (ok, msg) = run_checker_on_json_with_source(&forged_ab, Some(&chain_fl));
    assert!(!ok, "forged arr_bounds MUST be rejected by --source:\n{msg}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn upgrade2_nested_pure_calls_and_inout_cursor_parser_verified_and_checked() {
    let tmp = unique_tmp_dir("cursor");
    let fl_path = tmp.join("verified_cursor_parser.fl");
    let bin_path = tmp.join("verified_cursor_parser_bin");
    std::fs::write(
        &fl_path,
        r#"
// Verified pure predicates & nested pure helpers
fn is_ws(b: u8) -> u64
  ensures result <= 1
{
  if b == 32 || b == 9 || b == 10 || b == 13 { return 1 }
  0
} proof { omega }

fn is_ident(b: u8) -> u64
  ensures result <= 1
{
  if (b >= 97 && b <= 122) || (b >= 65 && b <= 90) || (b >= 48 && b <= 57) || b == 95 {
    return 1
  }
  0
} proof { omega }

fn clamp_step(n: usize, cap: usize) -> usize
  requires cap <= 1000
  ensures result <= n
  ensures result <= cap
{
  if n > cap { return cap }
  n
} proof { omega }

fn add_bounded(a: usize, b: usize) -> usize
  requires a <= 1000000
  requires b <= 1000000
  ensures result == a + b
{
  a + b
} proof { omega }

// Nested pure calls: `f(g(x))`, binary expressions with multiple pure calls, short-circuit `if a && g(x)`
fn nested_pure_chain(src: Slice<u8>, i: usize) -> usize
  requires src.len <= 1000000
  requires i <= src.len
  ensures result <= 2000
{
  let rem = src.len - i
  let stepped = add_bounded(clamp_step(rem, 500), clamp_step(rem, 500))
  if i < src.len && is_ws(src[i]) == 1 {
    return add_bounded(stepped, 1)
  }
  stepped
} proof { omega }

// Free `inout` cursor-advancing helper
fn skip_ws_free(src: Slice<u8>, inout pos: usize)
  requires pos <= src.len
  ensures pos >= old(pos)
  ensures pos <= src.len
{
  while pos < src.len
    invariant pos >= old(pos)
    invariant pos <= src.len
    decreases src.len - pos
  {
    if is_ws(src[pos]) == 0 {
      return
    }
    pos = pos + 1
  }
} proof { omega }

// Struct + `impl` cursor with borrowed `self` and `inout self` methods
struct Cursor {
  pos: usize,
  len: usize,
}

impl Cursor {
  fn remaining(self) -> usize
    requires self.pos <= self.len
    ensures result == self.len - self.pos
  {
    self.len - self.pos
  } proof { omega }

  fn advance(inout self, n: usize)
    requires self.pos <= self.len
    requires n <= self.len - self.pos
    ensures self.pos == old(self.pos) + n
    ensures self.len == old(self.len)
    ensures self.pos <= self.len
  {
    self.pos = self.pos + n
  } proof { omega }

  fn skip_ws(inout self, src: Slice<u8>)
    requires self.len == src.len
    requires self.pos <= self.len
    ensures self.pos >= old(self.pos)
    ensures self.pos <= self.len
    ensures self.len == old(self.len)
  {
    while self.pos < src.len
      invariant self.pos >= old(self.pos)
      invariant self.pos <= self.len
      invariant self.len == old(self.len)
      invariant self.len == src.len
      decreases src.len - self.pos
    {
      if is_ws(src[self.pos]) == 0 {
        return
      }
      self.advance(1)
    }
  } proof { omega }

  fn skip_ident(inout self, src: Slice<u8>) -> usize
    requires self.len == src.len
    requires self.pos <= self.len
    ensures self.pos >= old(self.pos)
    ensures self.pos <= self.len
    ensures self.len == old(self.len)
    ensures result == self.pos - old(self.pos)
  {
    let start: usize = self.pos
    while self.pos < src.len
      invariant start == old(self.pos)
      invariant self.pos >= start
      invariant self.pos <= self.len
      invariant self.len == old(self.len)
      invariant self.len == src.len
      decreases src.len - self.pos
    {
      if is_ident(src[self.pos]) == 0 {
        return self.pos - start
      }
      self.advance(1)
    }
    self.pos - start
  } proof { omega }
}

// End-to-end verified parser combining `Cursor` `inout self` methods, free `inout` helpers,
// and nested pure calls (`clamp_step(cur.remaining(), 16)`).
fn parse_two_tokens(src: Slice<u8>) -> usize
  requires src.len <= 1000000
  ensures result <= src.len
{
  let mut cur = Cursor { pos: 0, len: src.len }
  cur.skip_ws(src)
  let len1 = cur.skip_ident(src)
  // Also advance via free `inout` helper on a struct field!
  skip_ws_free(src, inout cur.pos)
  let len2 = cur.skip_ident(src)
  let _ = clamp_step(cur.remaining(), 16)
  add_bounded(len1, len2)
} proof { omega }

fn main() with { Fs } {
  let s = "   alpha   beta_42  "
  let total_tok_chars = parse_two_tokens(s)
  let chain = nested_pure_chain(s, 0)
  Fs.print_u64(total_tok_chars)
  Fs.print_u64(chain)
}
"#,
    )
    .unwrap();

    // 1. Verify + emit proof trace + independently verify EVERY VC with `flint-check-proof`!
    let (_json, chk_out) = emit_and_check_file(&fl_path);
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "cursor parser proof trace failed checker: {chk_out}"
    );

    // 2. Build native binary and execute live!
    let build = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "build",
            "--no-cache",
            fl_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("build verified_cursor_parser");
    assert!(
        build.status.success(),
        "build failed:\n{}\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(&bin_path)
        .output()
        .expect("run verified_cursor_parser");
    assert!(run.status.success(), "runtime exit non-zero");
    let stdout = String::from_utf8_lossy(&run.stdout);
    // "alpha" (5) + "beta_42" (7) = 12; rem = 20 -> clamp_step(20,500)*2 = 40, s[0] == ' ' -> +1 = 41
    assert_eq!(stdout.trim(), "12\n41", "unexpected runtime output: {stdout}");

    // 3. Negative test: nested pure call violating inner `requires` MUST be rejected with F401
    let bad_fl = tmp.join("bad_nested_req.fl");
    std::fs::write(
        &bad_fl,
        r#"
fn need_pos(x: u64) -> u64
  requires x >= 10
  ensures result == x
{ x } proof { omega }

fn outer(a: u64) -> u64
  ensures result == a + 1
{
  need_pos(a) + 1
} proof { omega }
"#,
    )
    .unwrap();
    let bad_out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", "--no-cache", bad_fl.to_str().unwrap()])
        .output()
        .expect("check bad_nested_req");
    assert!(
        !bad_out.status.success(),
        "nested pure call violating inner requires MUST be rejected!"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "slow: uncached GGUF + imported weights proof sweep (run with -- --include-ignored)"]
fn strict_source_bound_gguf_resolves_imported_lemmas() {
    // Regression test: `packages/verified_weights/gguf.fl` imports `pkg:verified_weights/proofs.fl`
    // and `std/bytes.fl`. Strict `flint-check-proof --source` must resolve imported lemmas and
    // verify all VCs with zero unmatched-VC errors and without `--allow-unbound-fn`.
    let root = workspace_root();
    let gguf_path = root.join("packages/verified_weights/gguf.fl");
    let (_json, chk_out) = emit_and_check_file(&gguf_path);
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "strict flint-check-proof --source failed on gguf.fl:\n{chk_out}"
    );
}

#[test]
fn proof_trace_numbering_is_byte_identical_across_job_counts() {
    // Regression test: proof trace emission (including Skolem variable numbering across
    // multi-conjunct `SplitAnd` goals with nested `forall` / `exists` quantifiers) MUST be
    // 100% byte-for-byte identical across `FLINT_PROOF_JOBS=1`, `4`, and `16` (twice each),
    // and accepted by `flint-check-proof --source --strict-termination`.
    let root = workspace_root();
    let tmp = unique_tmp_dir("determinism");

    // 1. Multi-conjunct quantified stress program that directly exercises parallel `SplitAnd`
    //    with nested Skolemization across conjuncts.
    let multi_fl = tmp.join("multi_conjunct_quant.fl");
    std::fs::write(
        &multi_fl,
        r#"
theorem multi_conjunct_skolem_determinism(
  a: Slice<u64>,
  b: Slice<u64>,
  c: Slice<u64>,
  n: usize,
  k: usize
)
  requires a.len == n && b.len == n && c.len == n && k <= n && n <= 1000
  requires forall i in 0..n: (a[i] <= 100 && b[i] <= 100 && c[i] == a[i] + b[i])
  requires forall i in 0..k: (a[i] == b[i])
  ensures (forall i in 0..n: (c[i] <= 200))
       && (forall j in 0..k: (c[j] == 2 * a[j]))
       && (forall p in 0..k: forall q in 0..n: (a[p] + b[q] <= 200))
       && (forall r in 0..n: (a[r] <= c[r] && b[r] <= c[r]))
       && (forall s in 0..k: (b[s] == a[s] && c[s] <= 200))
       && (forall t in 0..n: (c[t] >= a[t]))
{
  omega
}

fn check_multi_ensures(a: Slice<u64>, b: Slice<u64>, n: usize) -> usize
  requires a.len == n && b.len == n && n <= 500
  requires forall i in 0..n: (a[i] <= 50 && b[i] <= 50)
  ensures result == n
  ensures forall i in 0..n: (a[i] + b[i] <= 100)
  ensures forall j in 0..n: (a[j] <= 50)
  ensures forall k in 0..n: (b[k] <= 50)
  ensures forall p in 0..n: forall q in 0..n: (a[p] + b[q] <= 100)
{
  n
} proof { omega }
"#,
    )
    .expect("write multi_conjunct_quant.fl");

    let emit_with_jobs = |fl_path: &Path, jobs: usize, run_id: usize| -> String {
        let trace_path = tmp.join(format!(
            "{}_j{jobs}_r{run_id}.json",
            fl_path.file_stem().unwrap().to_string_lossy()
        ));
        let out = Command::new(flint_bin())
            .current_dir(&root)
            .env("FLINT_PROOF_JOBS", jobs.to_string())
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
        assert!(
            out.status.success(),
            "flint explain failed on {} with FLINT_PROOF_JOBS={jobs} (run {run_id}):\nstdout:\n{}\nstderr:\n{}",
            fl_path.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        std::fs::read_to_string(&trace_path).expect("read trace json")
    };

    let targets: Vec<(&str, PathBuf)> = vec![
        ("multi_conjunct_quant.fl", multi_fl.clone()),
        (
            "examples/verified_paged_kv.fl",
            root.join("examples/verified_paged_kv.fl"),
        ),
    ];

    for (label, fl_path) in &targets {
        let baseline = emit_with_jobs(fl_path, 1, 0);
        assert!(
            baseline.contains("__sk_"),
            "{label} trace should contain Skolem variables to exercise numbering determinism"
        );
        assert!(
            !baseline.contains("__sk_10000"),
            "{label} trace must not contain worker-offset Skolem numbering (`__sk_10000*`)"
        );

        for &(jobs, run_id) in &[(1, 1), (4, 0), (4, 1), (16, 0), (16, 1)] {
            let candidate = emit_with_jobs(fl_path, jobs, run_id);
            if candidate != baseline {
                let diff_pos = baseline
                    .bytes()
                    .zip(candidate.bytes())
                    .position(|(a, b)| a != b)
                    .unwrap_or_else(|| baseline.len().min(candidate.len()));
                let lo = diff_pos.saturating_sub(80);
                let hi_b = (diff_pos + 120).min(baseline.len());
                let hi_c = (diff_pos + 120).min(candidate.len());
                panic!(
                    "NON-DETERMINISTIC proof trace on {label} for FLINT_PROOF_JOBS={jobs} run #{run_id} vs FLINT_PROOF_JOBS=1 run #0 (first diff at byte {diff_pos}):\n  baseline:  {:?}\n  candidate: {:?}",
                    &baseline[lo..hi_b],
                    &candidate[lo..hi_c],
                );
            }
        }

        // Verify strict source-bound + strict-termination acceptance on the deterministic trace.
        let check_path = tmp.join(format!(
            "{}_check.json",
            fl_path.file_stem().unwrap().to_string_lossy()
        ));
        std::fs::write(&check_path, &baseline).expect("write check trace");
        let chk = Command::new(check_proof_bin())
            .args([
                "--source",
                fl_path.to_str().unwrap(),
                "--strict-termination",
                check_path.to_str().unwrap(),
            ])
            .output()
            .expect("spawn flint-check-proof");
        let chk_out = String::from_utf8_lossy(&chk.stdout);
        let chk_err = String::from_utf8_lossy(&chk.stderr);
        assert!(
            chk.status.success(),
            "flint-check-proof --source --strict-termination REJECTED deterministic trace for {label}:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
        );
        assert!(
            chk_out.starts_with("OK (source-bound): verified "),
            "unexpected checker output for {label}:\n{chk_out}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
