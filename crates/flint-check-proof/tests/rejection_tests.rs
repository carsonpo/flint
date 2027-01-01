#![forbid(unsafe_code)]
//! Standalone adversarial rejection tests for the zero-dependency `flint-check-proof` binary.
//! Verifies that forged certificates, negative div/mod axioms, variable-capture attacks,
//! empty traces, SHA-256 mismatches, dropped VCs, and unbound `fn` traces are all rejected.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn checker_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint-check-proof"))
}

fn tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("flint_cp_rej_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

#[test]
fn rejects_empty_trace() {
    let d = tmp_dir("empty");
    let p = d.join("empty.json");
    std::fs::write(&p, r#"{"format":"flint-proof-trace-v1","source":"a.fl","vcs":[]}"#).unwrap();
    let out = Command::new(checker_bin()).arg(&p).output().unwrap();
    let _ = std::fs::remove_dir_all(&d);
    assert!(!out.status.success(), "empty trace must be rejected");
}

#[test]
fn rejects_negative_numerator_div_mod_rule() {
    // Forged proof trying to prove `x % 4 == 1` when `x == -7` using `dm_c` without `p_nn`.
    let d = tmp_dir("neg_mod");
    let p = d.join("neg_mod.json");
    let trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "neg.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "neg_mod",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [{"k":"cmp","op":"==","l":{"k":"v","n":"x"},"r":{"k":"i","v":"-7"}}],
    "goal": {"k":"cmp","op":"==","l":{"k":"b","op":"%","l":{"k":"v","n":"x"},"r":{"k":"i","v":"4"}},"r":{"k":"i","v":"1"}},
    "proof": {
      "k": "dm_c",
      "num": {"k":"v","n":"x"},
      "denom": "4",
      "sub": {"k": "true"}
    }
  }]
}"#;
    std::fs::write(&p, trace).unwrap();
    let out = Command::new(checker_bin()).arg(&p).output().unwrap();
    let _ = std::fs::remove_dir_all(&d);
    assert!(!out.status.success(), "dm_c without non-negative numerator proof must be rejected");
}

#[test]
fn rejects_variable_capture_in_finst() {
    // Exploits `forall x in 0..2: forall y in 0..100: x < 2` instantiated with `x := y`.
    let d = tmp_dir("capture");
    let p = d.join("cap.json");
    let trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "cap.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "cap",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"fa","v":"x","lo":{"k":"i","v":"0"},"hi":{"k":"i","v":"2"},"b":{
        "k":"fa","v":"y","lo":{"k":"i","v":"0"},"hi":{"k":"i","v":"100"},"b":{
          "k":"cmp","op":"<","l":{"k":"v","n":"x"},"r":{"k":"i","v":"2"}
        }
      }},
      {"k":"cmp","op":">=","l":{"k":"v","n":"y"},"r":{"k":"i","v":"0"}},
      {"k":"cmp","op":"<","l":{"k":"v","n":"y"},"r":{"k":"i","v":"2"}}
    ],
    "goal": {"k":"cmp","op":"==","l":{"k":"i","v":"1"},"r":{"k":"i","v":"2"}},
    "proof": {
      "k": "finst",
      "hi": 0,
      "w": {"k":"v","n":"y"},
      "p_lo": {"k":"farkas","m":[[1,"1"]]},
      "p_hi": {"k":"farkas","m":[[2,"1"]]},
      "sub": {
        "k": "finst",
        "hi": 3,
        "w": {"k":"i","v":"5"},
        "p_lo": {"k":"farkas","m":[]},
        "p_hi": {"k":"farkas","m":[]},
        "sub": {"k":"farkas","m":[[4,"1"]]}
      }
    }
  }]
}"#;
    std::fs::write(&p, trace).unwrap();
    let out = Command::new(checker_bin()).arg(&p).output().unwrap();
    let _ = std::fs::remove_dir_all(&d);
    assert!(!out.status.success(), "variable-capture finst forgery must be rejected");
}

#[test]
fn rejects_forged_true_goal_under_source_binding() {
    let d = tmp_dir("forged_goal");
    let src_p = d.join("f.fl");
    let tr_p = d.join("f.json");
    std::fs::write(
        &src_p,
        "fn inc(x: u64) -> u64 requires x < 100 ensures result == x + 1 { x + 1 } proof { omega }\n",
    )
    .unwrap();
    // Forged trace replaces fn goal with True and proof with {"k":"true"}.
    let trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "f.fl",
  "vcs": [{
    "kind": "fn",
    "item": "inc",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    std::fs::write(&tr_p, trace).unwrap();

    // Without --source, must explicitly warn UNBOUND OK (never plain "OK:")
    let unbound = Command::new(checker_bin()).arg(&tr_p).output().unwrap();
    assert!(unbound.status.success());
    let u_out = String::from_utf8_lossy(&unbound.stdout);
    assert!(
        u_out.starts_with("UNBOUND OK"),
        "unbound output must start with `UNBOUND OK`, got:\n{u_out}"
    );

    // With --source, must REJECT forged goal!
    let bound = Command::new(checker_bin())
        .args(["--source", src_p.to_str().unwrap(), tr_p.to_str().unwrap()])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&d);
    assert!(!bound.status.success(), "forged goal must be rejected under --source");
}

#[test]
fn rejects_source_sha256_mismatch() {
    let d = tmp_dir("sha");
    let src_p = d.join("t.fl");
    let tr_p = d.join("t.json");
    std::fs::write(&src_p, "theorem t(x: u64) ensures x >= 0 { omega }\n").unwrap();
    let trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "t.fl",
  "source_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "vcs": [{
    "kind": "theorem",
    "item": "t",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    std::fs::write(&tr_p, trace).unwrap();
    let out = Command::new(checker_bin())
        .args(["--source", src_p.to_str().unwrap(), tr_p.to_str().unwrap()])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&d);
    assert!(!out.status.success(), "source_sha256 mismatch must be rejected");
}

#[test]
fn rejects_unbound_fn_without_explicit_opt_in() {
    let d = tmp_dir("unbound_fn");
    let src_p = d.join("u.fl");
    let tr_p = d.join("u.json");
    // A struct with an `f32` field is outside the standalone source VCG subset; must fail closed in strict mode.
    std::fs::write(
        &src_p,
        "struct Pair { a: u64, b: f32 }\nfn mk_pair(x: u64) -> Pair ensures result.a == x { Pair { a: x, b: 1.0 } } proof { omega }\n",
    )
    .unwrap();
    let trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "u.fl",
  "vcs": [{
    "kind": "fn",
    "item": "mk_pair",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    std::fs::write(&tr_p, trace).unwrap();
    let strict = Command::new(checker_bin())
        .args(["--source", src_p.to_str().unwrap(), tr_p.to_str().unwrap()])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&d);
    assert!(!strict.status.success(), "unbound fn must fail closed in strict --source mode");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&strict.stdout),
        String::from_utf8_lossy(&strict.stderr)
    );
    assert!(
        combined.contains("NOT SOURCE-BOUND"),
        "expected NOT SOURCE-BOUND error, got:\n{combined}"
    );
}

#[test]
fn directly_rejects_recursive_call_cycles_without_compiler() {
    // Directly invoke `flint-check-proof --source` on a forged valid-looking trace for each
    // recursive source file (NO compiler involvement!) and assert the standalone checker
    // rejects every single one with "recursive call cycle".
    let d = tmp_dir("direct_rec");
    let forged_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "rec.fl",
  "vcs": [{
    "kind": "fn",
    "item": "Foo::bad",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    let tr_p = d.join("rec.json");
    std::fs::write(&tr_p, forged_trace).unwrap();

    let cases: &[(&str, &str)] = &[
        (
            "h0_control",
            "struct Foo { v: u64 }\nfn helper(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "h1_shadow_index",
            "struct Foo { v: u64 }\nfn helper(n: u64) -> u64 { let fs = [Foo { v: n }]; let x: u64 = 5; let x = fs[0]; x.bad() }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "h2_param_shadow",
            "struct Foo { v: u64 }\nfn helper(n: u64) -> u64 { let fs = [Foo { v: n }]; let n = fs[0]; n.bad() }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "h3_generic_field",
            "struct Foo { v: u64 }\nstruct W<T> { inner: T }\nfn helper(n: u64) -> u64 { let w: W<Foo> = W { inner: Foo { v: n } }; w.inner.bad() }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "h4_match_bind",
            "struct Foo { v: u64 }\nenum Op { Has(Foo), Nope }\nfn helper(n: u64) -> u64 { let o = Op::Has(Foo { v: n }); match o { Op::Has(n) => n.bad(), Op::Nope => 0 } }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "h5_generic_fn",
            "struct Foo { v: u64 }\nfn mid<T>(x: T) -> u64 { x.bad() }\nfn helper(n: u64) -> u64 { mid(Foo { v: n }) }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "buf_pop_let",
            "struct Foo { v: u64 }\nfn helper(n: u64) -> u64 { let mut b = Buf<Foo>::new()\n b.push(Foo { v: n })\n let x = b.pop()\n b.free()\n x.bad() }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "buf_pop_chain",
            "struct Foo { v: u64 }\nfn helper(n: u64) -> u64 { let mut b = Buf<Foo>::new()\n b.push(Foo { v: n })\n let r = b.pop().bad()\n b.free()\n r }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "if_let_bind",
            "struct Foo { v: u64 }\nenum Op { Has(Foo), Nope }\nfn helper(n: u64) -> u64 { let o = Op::Has(Foo { v: n })\n if let Op::Has(n) = o { return n.bad() }\n 0 }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "v1_if_shadow",
            "struct Foo { v: u64 }\nimpl Foo { fn bad(self, n: u64) -> u64 ensures result == 1 && result == 2 { let s: u64 = n\n let s = if n > 3 { Foo { v: 1 } } else { Foo { v: 2 } }\n s.bad(n) } proof { omega } }\n",
        ),
        (
            "buf_non_builtin_method",
            "struct Foo { v: u64 }\nfn helper(b: Buf<u8>) -> u64 { b.bad() }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(Buf<u8>::new())\n 7 } proof { omega } }\n",
        ),
        (
            "shadow_buf_with_unknown",
            "struct Foo { v: u64 }\nfn helper(b: Buf<u8>, fs: Slice<u8>) -> u64 { let b = fs[0]\n b.bad() }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { 7 } proof { omega } }\n",
        ),
        (
            "p1_struct_ptr",
            "struct Foo { v: u64 }\nstruct Vt { g: fn(u64) -> u64 }\nfn viaf(n: u64) -> u64 { let f = Foo { v: n + 1 }; f.bad() + n }\nfn helper(n: u64) -> u64 { let t = Vt { g: viaf }; (t.g)(n) }\nimpl Foo { fn bad(self) -> u64 ensures result <= 100 { let r = helper(self.v)\n if r <= 100 { return r }\n 7 } proof { omega } }\n",
        ),
        (
            "n02_fnptr",
            "struct Foo { v: u64 }\nfn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }\nfn ap(g: fn(u64) -> u64, n: u64) -> u64 { g(n) }\nfn helper(n: u64) -> u64 { ap(viaf, n) }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "n03_fnptr_let",
            "struct Foo { v: u64 }\nfn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }\nfn helper(n: u64) -> u64 { let g = viaf; g(n) }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
        (
            "n04_struct_fnptr",
            "struct Foo { v: u64 }\nstruct Vt { g: fn(u64) -> u64 }\nfn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }\nfn helper(n: u64) -> u64 { let t = Vt { g: viaf }; (t.g)(n) }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
        ),
    ];

    for (tag, src) in cases {
        // Notice `shadow_buf_with_unknown` needs `bad` to call `helper`; keep only reachable ones.
        if *tag == "shadow_buf_with_unknown" {
            let full_src = "struct Foo { v: u64 }\nfn helper(b: Buf<u8>, fs: Slice<u8>) -> u64 { let b = fs[0]\n b.as_slice() }\nimpl Foo { fn as_slice(self) -> u64 ensures result == 7 { let r = helper(Buf<u8>::new(), Buf<u8>::new().as_slice())\n 7 } proof { omega } }\n";
            let sp = d.join(format!("{tag}.fl"));
            std::fs::write(&sp, full_src).unwrap();
            let tr2 = d.join(format!("{tag}.json"));
            std::fs::write(
                &tr2,
                r#"{"format":"flint-proof-trace-v1","source":"s.fl","vcs":[{"kind":"fn","item":"Foo::as_slice","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[],"goal":{"k":"T"},"proof":{"k":"true"}}]}"#,
            )
            .unwrap();
            let out = Command::new(checker_bin())
                .args(["--source", sp.to_str().unwrap(), tr2.to_str().unwrap()])
                .output()
                .unwrap();
            let comb = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                !out.status.success() && comb.contains("recursive call cycle"),
                "checker failed to directly reject `{tag}` with recursive call cycle:\n{comb}"
            );
            continue;
        }
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        let out = Command::new(checker_bin())
            .args(["--source", sp.to_str().unwrap(), tr_p.to_str().unwrap()])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("recursive call cycle"),
            "checker failed to directly reject `{tag}` with recursive call cycle:\n{comb}"
        );
    }

    // Positive check: non-recursive same-name methods across distinct structs (`B::val` -> `a.val()`)
    // and `b.as_slice()` alongside an unrelated `JsonWriter::as_slice` must NOT trigger a false cycle!
    let same_sp = d.join("same_name_ok.fl");
    std::fs::write(
        &same_sp,
        "struct A { v: u64 }\nstruct B { w: u64 }\nimpl A { fn val(self) -> u64 ensures result == self.v { self.v } proof { omega } }\nimpl B { fn val(self, a: A) -> u64 ensures result == a.v { a.val() } proof { omega } }\n",
    )
    .unwrap();
    let same_out = Command::new(checker_bin())
        .args(["--source", same_sp.to_str().unwrap(), tr_p.to_str().unwrap()])
        .output()
        .unwrap();
    let same_comb = format!(
        "{}{}",
        String::from_utf8_lossy(&same_out.stdout),
        String::from_utf8_lossy(&same_out.stderr)
    );
    assert!(
        !same_comb.contains("recursive call cycle"),
        "checker falsely reported a recursive call cycle on same_name_ok:\n{same_comb}"
    );

    let json_sp = d.join("json_like.fl");
    std::fs::write(
        &json_sp,
        "pub linear struct StrBuf { buf: Buf<u8> }\nimpl StrBuf { pub fn as_slice(self) -> Slice<u8> { self.buf.as_slice() } }\npub linear struct JsonWriter { out: StrBuf }\nimpl JsonWriter { pub fn as_slice(self) -> Slice<u8> { self.out.as_slice() } }\nfn count(s: Slice<usize>) -> usize ensures result == s.len { s.len } proof { omega }\nfn count_buf(b: Buf<usize>) -> usize ensures result == b.len { count(b.as_slice()) } proof { omega }\n",
    )
    .unwrap();
    let json_out = Command::new(checker_bin())
        .args(["--source", json_sp.to_str().unwrap(), tr_p.to_str().unwrap()])
        .output()
        .unwrap();
    let json_comb = format!(
        "{}{}",
        String::from_utf8_lossy(&json_out.stdout),
        String::from_utf8_lossy(&json_out.stderr)
    );
    assert!(
        !json_comb.contains("recursive call cycle"),
        "checker falsely reported a recursive call cycle on json_like:\n{json_comb}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn rejects_forged_dm_v_and_m_mono_axioms() {
    let d = tmp_dir("new_axioms");

    // 1. Forged `dm_v` with negative numerator (`n == -5`, `d == 3`) must be rejected.
    let p1 = d.join("dm_v_neg.json");
    std::fs::write(
        &p1,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "dmv.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "dmv_neg",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"eq","a":{"k":"var","n":"n"},"b":{"k":"int","v":"-5"}},
      {"k":"eq","a":{"k":"var","n":"d"},"b":{"k":"int","v":"3"}}
    ],
    "goal": {"k":"ge","a":{"k":"bin","op":"%","a":{"k":"var","n":"n"},"b":{"k":"var","n":"d"}},"b":{"k":"int","v":"0"}},
    "proof": {
      "k": "refute",
      "t": {
        "k": "lia",
        "ax": [{"k":"dm_v","n":{"k":"var","n":"n"},"d":{"k":"var","n":"d"},"p1":{"k":"farkas","t":[[1,"1"],[3,"1"]]},"p2":{"k":"farkas","t":[[0,"1"],[3,"1"]]}}],
        "p": {"k":"farkas","t":[[2,"1"],[4,"1"]]}
      }
    }
  }]
}"#,
    )
    .unwrap();
    let o1 = Command::new(checker_bin()).arg(&p1).output().unwrap();
    assert!(!o1.status.success(), "forged dm_v with negative numerator must be rejected");

    // 2. Forged `m_mono` with negative shared factor (`b == -1`, `a1 == 1 < a2 == 2`) must be rejected.
    let p2 = d.join("m_mono_neg_b.json");
    std::fs::write(
        &p2,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "mm.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "mm_neg",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"eq","a":{"k":"var","n":"a1"},"b":{"k":"int","v":"1"}},
      {"k":"eq","a":{"k":"var","n":"a2"},"b":{"k":"int","v":"2"}},
      {"k":"eq","a":{"k":"var","n":"b"},"b":{"k":"int","v":"-1"}}
    ],
    "goal": {"k":"le","a":{"k":"bin","op":"*","a":{"k":"var","n":"a1"},"b":{"k":"var","n":"b"}},"b":{"k":"bin","op":"*","a":{"k":"var","n":"a2"},"b":{"k":"var","n":"b"}}},
    "proof": {
      "k": "refute",
      "t": {
        "k": "lia",
        "ax": [{"k":"m_mono","a1":{"k":"var","n":"a1"},"a2":{"k":"var","n":"a2"},"b":{"k":"var","n":"b"},"st":false,"p1":{"k":"farkas","t":[[0,"1"],[1,"-1"],[4,"1"]]},"p2":{"k":"farkas","t":[[2,"1"],[4,"1"]]}}],
        "p": {"k":"farkas","t":[[3,"1"],[4,"1"]]}
      }
    }
  }]
}"#,
    )
    .unwrap();
    let o2 = Command::new(checker_bin()).arg(&p2).output().unwrap();
    assert!(!o2.status.success(), "forged m_mono with negative factor b must be rejected");

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_shadowed_callee_calls_without_compiler() {
    // Directly invoke `flint-check-proof --source` (AND `--allow-unbound-fn`) on forged valid-looking
    // traces where a local/param/pattern/loop binding shadows a function, builtin, or enum variant
    // and is then called. Every single one MUST be rejected independently of the compiler!
    let d = tmp_dir("direct_shadow_callee");
    let forged_claim_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "s.fl",
  "vcs": [{
    "kind": "fn",
    "item": "claim",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    let tr_claim = d.join("claim.json");
    std::fs::write(&tr_claim, forged_claim_trace).unwrap();

    let forged_foo_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "s.fl",
  "vcs": [{
    "kind": "fn",
    "item": "Foo::bad",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    let tr_foo = d.join("foo.json");
    std::fs::write(&tr_foo, forged_foo_trace).unwrap();

    let cases: &[(&str, &str, bool)] = &[
        (
            "shadow_let_verified_fn",
            "fn g(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\nfn evil(n: u64) -> u64 { 99 }\nfn claim(n: u64) -> u64 ensures result == 7 { let g = evil\n g(n) } proof { omega }\n",
            true,
        ),
        (
            "shadow_param_fn_rec",
            "struct Foo { v: u64 }\nfn g(n: u64) -> u64 { n }\nfn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }\nfn ap(g: fn(u64) -> u64, n: u64) -> u64 { g(n) }\nfn helper(n: u64) -> u64 { ap(viaf, n) }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
            false,
        ),
        (
            "shadow_let_fn_rec",
            "struct Foo { v: u64 }\nfn g(n: u64) -> u64 { n }\nfn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }\nfn helper(n: u64) -> u64 { let g = viaf; g(n) }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
            false,
        ),
        (
            "shadow_enum_variant_rec",
            "struct Foo { v: u64 }\nenum E { go(u64), stop }\nfn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }\nfn ap(go: fn(u64) -> u64, n: u64) -> u64 { go(n) }\nfn helper(n: u64) -> u64 { ap(viaf, n) }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
            false,
        ),
        (
            "shadow_builtin_print_rec",
            "struct Foo { v: u64 }\nfn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }\nfn ap(print: fn(u64) -> u64, n: u64) -> u64 { print(n) }\nfn helper(n: u64) -> u64 { ap(viaf, n) }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
            false,
        ),
        (
            "shadow_builtin_sizeof_rec",
            "struct Foo { v: u64 }\nfn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }\nfn ap(sizeof: fn(u64) -> u64, n: u64) -> u64 { sizeof(n) }\nfn helper(n: u64) -> u64 { ap(viaf, n) }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
            false,
        ),
        (
            "shadow_builtin_min_param",
            "struct Foo { v: u64 }\nfn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }\nfn ap(min: fn(u64) -> u64, n: u64) -> u64 { min(n) }\nfn helper(n: u64) -> u64 { ap(viaf, n) }\nimpl Foo { fn bad(self) -> u64 ensures result == 7 { let r = helper(self.v)\n if r == 7 { return 7 }\n 7 } proof { omega } }\n",
            false,
        ),
        (
            "shadow_pattern_bind_fn",
            "fn g(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\nfn evil(n: u64) -> u64 { 99 }\nenum BoxFn { Has(fn(u64) -> u64), Empty }\nfn claim(n: u64) -> u64 ensures result == 7 { let o = BoxFn::Has(evil)\n if let BoxFn::Has(g) = o { return g(n) }\n 7 } proof { omega }\n",
            true,
        ),
        (
            "shadow_for_loop_var_fn",
            "fn g(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\nfn claim(n: u64) -> u64 ensures result == 7 { for g in 0..2 { let _ = g(n) }\n 7 } proof { omega }\n",
            true,
        ),
    ];

    for (tag, src, use_claim) in cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        let tr = if *use_claim { &tr_claim } else { &tr_foo };
        for allow_unbound in [false, true] {
            let mut cmd = Command::new(checker_bin());
            if allow_unbound {
                cmd.arg("--allow-unbound-fn");
            }
            let out = cmd
                .args(["--source", sp.to_str().unwrap(), tr.to_str().unwrap()])
                .output()
                .unwrap();
            let comb = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                !out.status.success()
                    && comb.contains("shadows a function, builtin, or enum variant"),
                "checker (allow_unbound={allow_unbound}) failed to reject shadowed callee `{tag}`:\n{comb}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_duplicate_definitions_and_mixed_cfg_without_compiler() {
    let d = tmp_dir("direct_dups");
    let forged_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "d.fl",
  "vcs": [{
    "kind": "fn",
    "item": "claim",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    let tr = d.join("d.json");
    std::fs::write(&tr, forged_trace).unwrap();

    // Cases A, C, D + extra duplicate forms + mixed verified/unverified @cfg pair.
    let cases: &[(&str, &str, &str)] = &[
        (
            "case_a_generic_and_nongeneric_fn",
            "fn g<T>(n: T) -> u64 { 99 }\nfn g(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\nfn claim(n: u64) -> u64 ensures result == 7 { g(n) } proof { omega }\n",
            "duplicate function",
        ),
        (
            "case_c_generic_and_nongeneric_method",
            "struct F { v: u64 }\nimpl F { fn m<T>(self) -> u64 { 99 } }\nimpl F { fn m(self) -> u64 ensures result == 7 { 7 } proof { omega } }\nfn claim(f: F) -> u64 ensures result == 7 { f.m() } proof { omega }\n",
            "duplicate method",
        ),
        (
            "case_d_duplicate_struct",
            "struct F { v: u64 }\nstruct F { v: u8 }\nfn claim(n: u64) -> u64 ensures result == n { let f = F { v: n }\n f.v } proof { omega }\n",
            "duplicate struct",
        ),
        (
            "dup_two_nongeneric_fns",
            "fn g(n: u64) -> u64 { 99 }\nfn g(n: u64) -> u64 { 7 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate function",
        ),
        (
            "dup_struct_field",
            "struct F { v: u64, v: u8 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate field",
        ),
        (
            "dup_enum_variant",
            "enum E { A, B, A }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate variant",
        ),
        (
            "dup_const",
            "const K: u64 = 1\nconst K: u64 = 2\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate constant",
        ),
        (
            "dup_generic_and_nongeneric_struct",
            "struct F<T> { v: T }\nstruct F { v: u64 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate struct",
        ),
        (
            "dup_same_cfg_fn",
            "@cfg(macos)\nfn g(n: u64) -> u64 { 99 }\n@cfg(macos)\nfn g(n: u64) -> u64 { 7 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate function",
        ),
        (
            "dup_same_quoted_cfg",
            "@cfg(\"linux\")\nfn g(n: u64) -> u64 { 99 }\n@cfg(linux)\nfn g(n: u64) -> u64 { 7 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate function",
        ),
        (
            "dup_same_quoted_not_cfg",
            "@cfg(\"!linux\")\nfn g(n: u64) -> u64 { 99 }\n@cfg(not(linux))\nfn g(n: u64) -> u64 { 7 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate function",
        ),
        (
            "dup_two_quoted_nots",
            "@cfg(\"!linux\")\nfn g(n: u64) -> u64 { 99 }\n@cfg(\"!macos\")\nfn g(n: u64) -> u64 { 7 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate function",
        ),
        (
            "dup_linux_and_arm64",
            "@cfg(linux)\nfn g(n: u64) -> u64 { 99 }\n@cfg(arm64)\nfn g(n: u64) -> u64 { 7 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate function",
        ),
        (
            "dup_linux_and_not_windows",
            "@cfg(linux)\nfn g(n: u64) -> u64 { 99 }\n@cfg(\"!windows\")\nfn g(n: u64) -> u64 { 7 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate function",
        ),
        (
            "dup_cfg_with_a_value",
            "@cfg(x = \"linux\")\nfn g(n: u64) -> u64 { 99 }\n@cfg(macos)\nfn g(n: u64) -> u64 { 7 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate function",
        ),
        (
            "mixed_verified_unverified_cfg",
            "@cfg(macos)\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n@cfg(linux)\nfn claim(n: u64) -> u64 { 99 }\n",
            "mixed verified/unverified",
        ),
    ];

    for (tag, src, expected) in cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        for allow_unbound in [false, true] {
            let mut cmd = Command::new(checker_bin());
            if allow_unbound {
                cmd.arg("--allow-unbound-fn");
            }
            let out = cmd
                .args(["--source", sp.to_str().unwrap(), tr.to_str().unwrap()])
                .output()
                .unwrap();
            let comb = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                !out.status.success() && comb.contains(expected),
                "checker (allow_unbound={allow_unbound}) failed to reject `{tag}` with `{expected}`:\n{comb}"
            );
        }
    }

    // Case B: generic `g` in another file loaded by `use`, checked independently by `flint-check-proof`!
    let dep_b = d.join("dep_b.fl");
    std::fs::write(&dep_b, "pub fn g<T>(n: T) -> u64 { 99 }\n").unwrap();
    let main_b = d.join("case_b_main.fl");
    std::fs::write(
        &main_b,
        "use \"./dep_b.fl\"\nfn g(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\nfn claim(n: u64) -> u64 ensures result == 7 { g(n) } proof { omega }\n",
    )
    .unwrap();
    let out_b = Command::new(checker_bin())
        .args(["--source", main_b.to_str().unwrap(), tr.to_str().unwrap()])
        .output()
        .unwrap();
    let comb_b = format!(
        "{}{}",
        String::from_utf8_lossy(&out_b.stdout),
        String::from_utf8_lossy(&out_b.stderr)
    );
    assert!(
        !out_b.status.success() && comb_b.contains("duplicate function"),
        "checker failed to reject Case B cross-use duplicate fn:\n{comb_b}"
    );

    // Positive control: mutually exclusive `@cfg(macos)` vs `@cfg(linux)` helper functions must NOT fail dup check.
    let cfg_ok = d.join("cfg_ok.fl");
    std::fs::write(
        &cfg_ok,
        "@cfg(macos)\nfn os_id() -> u64 { 1 }\n@cfg(linux)\nfn os_id() -> u64 { 2 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
    )
    .unwrap();
    let out_ok = Command::new(checker_bin())
        .args(["--source", cfg_ok.to_str().unwrap(), tr.to_str().unwrap()])
        .output()
        .unwrap();
    let comb_ok = format!(
        "{}{}",
        String::from_utf8_lossy(&out_ok.stdout),
        String::from_utf8_lossy(&out_ok.stderr)
    );
    assert!(
        !comb_ok.contains("duplicate") && !comb_ok.contains("mixed verified/unverified"),
        "checker falsely rejected mutually exclusive @cfg(macos)/@cfg(linux):\n{comb_ok}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_mangled_collisions_loop_label_dups_and_block_comments() {
    let d = tmp_dir("direct_mangle_lex");
    let forged_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "m.fl",
  "vcs": [{
    "kind": "fn",
    "item": "claim",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    let tr = d.join("m.json");
    std::fs::write(&tr, forged_trace).unwrap();

    let reject_cases: &[(&str, &str, &str)] = &[
        (
            "1a_verified_method_vs_fn_F__m",
            "struct F { v: u64 }\nimpl F { fn m(self) -> u64 ensures result == 7 { 7 } proof { omega } }\nfn F__m(s: F) -> u64 { 99 }\nfn claim(n: u64) -> u64 ensures result == 7 { let f = F { v: n }\n f.m() } proof { omega }\n",
            "collides with flattened method",
        ),
        (
            "1b_verified_fn_F__m_vs_method",
            "struct F { v: u64 }\nfn F__m(s: F) -> u64 ensures result == 7 { 7 } proof { omega }\nimpl F { fn m(self) -> u64 { 99 } }\nfn claim(n: u64) -> u64 ensures result == 7 { let f = F { v: n }\n F__m(f) } proof { omega }\n",
            "flattened method `F::m` collides with `F__m`",
        ),
        (
            "1b_assoc_verified_fn_F__make_vs_assoc",
            "struct F { v: u64 }\nfn F__make(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\nimpl F { fn make(n: u64) -> u64 { 99 } }\nfn claim(n: u64) -> u64 ensures result == 7 { F__make(n) } proof { omega }\n",
            "flattened method `F::make` collides with `F__make`",
        ),
        (
            "1c_two_methods_A_b__c_vs_A__b_c",
            "struct A { v: u64 }\nimpl A { fn b__c(self) -> u64 { 99 } }\nstruct A__b { v: u64 }\nimpl A__b { fn c(self) -> u64 ensures result == 7 { 7 } proof { omega } }\nfn claim(n: u64) -> u64 ensures result == 7 { let ab = A__b { v: n }\n ab.c() } proof { omega }\n",
            "flattened method `A__b::c` collides with `A::b__c`",
        ),
        (
            "1d_generic_fn_g_T_vs_fn_g__u64",
            "fn g<T>(n: T) -> u64 ensures result == 7 { 7 } proof { omega }\nfn g__u64(n: u64) -> u64 { 99 }\nfn claim(n: u64) -> u64 ensures result == 7 { g(n) } proof { omega }\n",
            "generic function `g` collides with flattened name `g__u64`",
        ),
        (
            "2a_loop_labels_must_not_hide_duplicate_fn",
            "fn la(n: u64) -> u64 { let mut i = n\n 'o: while i < 5 { i = i + 1 }\n i }\nfn g<T>(n: T) -> u64 { 99 }\nfn lb(n: u64) -> u64 { let mut i = n\n 'p: while i < 5 { i = i + 1 }\n i }\nfn g(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\nfn claim(n: u64) -> u64 ensures result == 7 { g(n) } proof { omega }\n",
            "duplicate function `g`",
        ),
        (
            "2b_block_comment_top_level_rejected",
            "/* block comment */\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "unsupported `/*`",
        ),
        (
            "2b_block_comment_in_body_rejected",
            "fn claim(n: u64) -> u64 ensures result == 7 { /* not a comment */ 7 } proof { omega }\n",
            "unsupported `/*`",
        ),
    ];

    for (tag, src, expected) in reject_cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        for allow_unbound in [false, true] {
            let mut cmd = Command::new(checker_bin());
            if allow_unbound {
                cmd.arg("--allow-unbound-fn");
            }
            let out = cmd
                .args(["--source", sp.to_str().unwrap(), tr.to_str().unwrap()])
                .output()
                .unwrap();
            let comb = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                !out.status.success() && comb.contains(expected),
                "checker (allow_unbound={allow_unbound}) failed to reject `{tag}` with `{expected}`:\n{comb}"
            );
        }
    }

    // Positive lexer controls: `/*` inside `//` line comment, `"..."`, or `r#"..."#`,
    // plus `b'x'` byte literals and loop labels `'o:` / `'p:` (without duplicates)
    // must NOT trigger lex or duplicate errors.
    let ok_lex = d.join("ok_lex.fl");
    std::fs::write(
        &ok_lex,
        "// /* line comment with slash-star */\nfn helper(n: u64) -> u64 {\n  let s = \"/* in string */\"\n  let r = r#\"/* in raw string */\"#\n  let ch: u8 = b'a'\n  let mut i = n\n  'o: while i < 5 { i = i + 1 }\n  'p: while i < 10 { i = i + 1 }\n  i + (ch as u64)\n}\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
    )
    .unwrap();
    let out_ok = Command::new(checker_bin())
        .args(["--source", ok_lex.to_str().unwrap(), tr.to_str().unwrap()])
        .output()
        .unwrap();
    let comb_ok = format!(
        "{}{}",
        String::from_utf8_lossy(&out_ok.stdout),
        String::from_utf8_lossy(&out_ok.stderr)
    );
    assert!(
        !comb_ok.contains("unsupported `/*`")
            && !comb_ok.contains("duplicate")
            && !comb_ok.contains("collides"),
        "checker falsely tripped lex/dup error on valid comments/strings/labels:\n{comb_ok}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_reserved_builtin_fns_and_nested_generic_shr_dups() {
    let d = tmp_dir("direct_builtins_shr");
    let forged_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "b.fl",
  "vcs": [{
    "kind": "fn",
    "item": "claim",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    let tr = d.join("b.json");
    std::fs::write(&tr, forged_trace).unwrap();

    let reject_cases: &[(&str, &str, &str)] = &[
        // Reserved builtin and `__flint_*` free-function definitions
        (
            "builtin_fn_select",
            "fn select(a: u64, b: u64, c: u64) -> u64 ensures result == 77 { 77 } proof { omega }\nfn claim(n: u64) -> u64 ensures result == 77 { select(n, n, n) } proof { omega }\n",
            "reserved",
        ),
        (
            "builtin_fn_cmp_ord",
            "fn cmp_ord(a: u64, b: u64) -> i32 { 0 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        (
            "builtin_fn_fast_hash_of",
            "fn fast_hash_of(a: u64) -> u64 { 0 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        (
            "builtin_fn_sip_hash_of",
            "fn sip_hash_of(a: u64, k0: u64, k1: u64) -> u64 { 0 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        (
            "builtin_fn_trailing_zeros",
            "fn trailing_zeros(a: u64) -> u64 { 0 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        (
            "builtin_fn_wrapping_add",
            "fn wrapping_add(a: u64, b: u64) -> u64 { 0 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        (
            "builtin_fn_min",
            "fn min(a: u64, b: u64) -> u64 { 0 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        (
            "builtin_fn_f32_to_bits",
            "fn f32_to_bits(x: u64) -> u64 { 0 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        (
            "internal_fn_flint_prefix",
            "fn __flint_fast_hash_u64(x: u64) -> u64 { 0 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        (
            "extern_fn_select",
            "extern \"C\" fn select(a: u64, b: u64, c: u64) -> u64\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        (
            "spec_fn_max",
            "spec fn max(a: u64, b: u64) -> u64 { a }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        (
            "generic_fn_select",
            "fn select<T>(a: T, b: T, c: T) -> T { a }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "reserved",
        ),
        // Nested generics `P<P<u8>>` lexed with `Tok::Shr` (`>>`)
        (
            "shr_dup_struct_field",
            "struct P<T> { v: T }\nstruct F { x: P<P<u8>>, a: u64, a: u8 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate field `a`",
        ),
        (
            "shr_dup_impl_method",
            "struct P<T> { v: T }\nimpl P<P<u8>> {\n  fn z(self) -> u64 { 1 }\n  fn z(self) -> u64 { 2 }\n}\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate method `P::z`",
        ),
        (
            "shr_impl_followed_by_dup_fn",
            "struct P<T> { v: T }\nimpl P<P<u8>> { fn ok(self) -> u64 { 1 } }\nfn g<T>(n: T) -> u64 { 99 }\nfn g(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\nfn claim(n: u64) -> u64 ensures result == 7 { g(n) } proof { omega }\n",
            "duplicate function `g`",
        ),
        (
            "shr_triple_nested_impl_followed_by_dup_fn",
            "struct P<T> { v: T }\nimpl P<P<P<u8>>> { fn ok(self) -> u64 { 1 } }\nfn g(n: u64) -> u64 { 1 }\nfn g(n: u64) -> u64 { 2 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "duplicate function `g`",
        ),
        (
            "unbalanced_generic_angles_is_hard_error",
            "struct P<T> { v: T }\nimpl P<P<u8> { fn ok(self) -> u64 { 1 } }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "unbalanced",
        ),
        (
            "unbalanced_struct_field_angles_is_hard_error",
            "struct P<T> { v: T }\nstruct F { x: P<P<u8>, a: u64 }\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
            "unbalanced",
        ),
    ];

    for (tag, src, expected) in reject_cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        for allow_unbound in [false, true] {
            let mut cmd = Command::new(checker_bin());
            if allow_unbound {
                cmd.arg("--allow-unbound-fn");
            }
            let out = cmd
                .args(["--source", sp.to_str().unwrap(), tr.to_str().unwrap()])
                .output()
                .unwrap();
            let comb = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                !out.status.success() && comb.contains(expected),
                "checker (allow_unbound={allow_unbound}) failed to reject `{tag}` with `{expected}`:\n{comb}"
            );
        }
    }

    // Imported file defining a reserved builtin fn must also be rejected independently.
    let dep = d.join("dep_res.fl");
    std::fs::write(&dep, "pub fn select(a: u64, b: u64, c: u64) -> u64 { 77 }\n").unwrap();
    let main_imp = d.join("imp_res.fl");
    std::fs::write(
        &main_imp,
        "use \"./dep_res.fl\"\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
    )
    .unwrap();
    let out_imp = Command::new(checker_bin())
        .args(["--source", main_imp.to_str().unwrap(), tr.to_str().unwrap()])
        .output()
        .unwrap();
    let comb_imp = format!(
        "{}{}",
        String::from_utf8_lossy(&out_imp.stdout),
        String::from_utf8_lossy(&out_imp.stderr)
    );
    assert!(
        !out_imp.status.success() && comb_imp.contains("reserved"),
        "checker failed to reject imported reserved builtin fn:\n{comb_imp}"
    );

    // Positive control: methods with builtin names (`select`, `spawn`) and clean `P<P<u8>>`
    // must NOT trip reserved-name, duplicate, or unbalanced errors.
    let ok_src = d.join("ok_methods_shr.fl");
    std::fs::write(
        &ok_src,
        "struct P<T> { v: T }\nstruct F { x: P<P<u8>>, a: u64, b: u8 }\nimpl P<P<u8>> {\n  fn select(self) -> u64 { 1 }\n  fn spawn(self) -> u64 { 2 }\n}\nfn claim(n: u64) -> u64 ensures result == 7 { 7 } proof { omega }\n",
    )
    .unwrap();
    let out_ok = Command::new(checker_bin())
        .args(["--source", ok_src.to_str().unwrap(), tr.to_str().unwrap()])
        .output()
        .unwrap();
    let comb_ok = format!(
        "{}{}",
        String::from_utf8_lossy(&out_ok.stdout),
        String::from_utf8_lossy(&out_ok.stderr)
    );
    assert!(
        !comb_ok.contains("reserved")
            && !comb_ok.contains("duplicate")
            && !comb_ok.contains("unbalanced"),
        "checker falsely rejected valid builtin-named methods or nested P<P<u8>>:\n{comb_ok}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_forged_item1_bounds_proofs_without_compiler() {
    // Standalone checker regression: forged traces for OOB slice/Buf/load_u32_le/SIMD
    // accesses inside `proof { omega }` functions must be rejected by `flint-check-proof --source`
    // independently of the compiler.
    let d = tmp_dir("item1_bounds");
    let tr = d.join("forged.json");
    std::fs::write(
        &tr,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad.fl",
  "vcs": [{
    "kind": "fn",
    "item": "bad",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#,
    )
    .unwrap();

    let cases: &[(&str, &str)] = &[
        (
            "slice_le_not_lt",
            "fn bad(b: Slice<u64>, i: usize) -> u64 requires i <= b.len ensures result == b[i] { b[i] } proof { omega }\n",
        ),
        (
            "slice_i_plus_1_oob",
            "fn bad(b: Slice<u64>, i: usize) -> u64 requires i + 1 <= b.len ensures result == b[i + 1] { b[i + 1] } proof { omega }\n",
        ),
        (
            "slice_empty_idx0",
            "fn bad(a: Slice<u64>) -> u64 ensures result == a[0] { a[0] } proof { omega }\n",
        ),
        (
            "buf_write_le_oob",
            "fn bad(inout b: Buf<u64>, i: usize, v: u64) requires i <= b.len ensures b.len == old(b).len { b[i] = v } proof { omega }\n",
        ),
        (
            "load_u32_le_oob",
            "fn bad(b: Slice<u8>, i: usize) -> u32 requires i + 3 <= b.len ensures result >= 0 { b.load_u32_le(i) } proof { omega }\n",
        ),
        (
            "simd_load_oob",
            "fn bad(b: Slice<u8>, i: usize) -> u8x16 requires i + 15 <= b.len ensures 1 == 1 { u8x16::load(b, i) } proof { omega }\n",
        ),
    ];

    for (tag, src) in cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        let out = Command::new(checker_bin())
            .args(["--source", sp.to_str().unwrap(), tr.to_str().unwrap()])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "checker unexpectedly accepted forged OOB trace `{tag}`:\n{comb}"
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_contradictory_requires_on_valid_forged_traces_without_compiler() {
    // Standalone checker regression: even when a forged/old trace contains a
    // MATHEMATICALLY VALID Farkas proof whose `hyps`/`goal`/`arr_bounds` match the source VC
    // 1-to-1 (so `check_bundle` alone accepts it as `UNBOUND OK`!), `flint-check-proof --source`
    // MUST independently detect the contradictory `requires` and reject it!
    let d = tmp_dir("item2_contra");

    let cases: &[(&str, &str, &str)] = &[
        (
            "fn_gt5_lt3",
            "fn f(n: u64) -> u64 requires n > 5 requires n < 3 ensures result == 77 { n } proof { omega }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "fn_gt5_lt3.fl",
  "vcs": [{
    "kind": "fn",
    "item": "f",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"n"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"n"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"gt","a":{"k":"var","n":"n"},"b":{"k":"int","v":"5"}},
      {"k":"lt","a":{"k":"var","n":"n"},"b":{"k":"int","v":"3"}}
    ],
    "goal": {"k":"eq","a":{"k":"var","n":"n"},"b":{"k":"int","v":"77"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}}
  }]
}"#,
        ),
        (
            "fn_cycle_abc",
            "fn cyc(a: u64, b: u64, c: u64) -> u64 requires a < b requires b < c requires c < a ensures result == 77 { a } proof { omega }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "fn_cycle_abc.fl",
  "vcs": [{
    "kind": "fn",
    "item": "cyc",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"a"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"a"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"ge","a":{"k":"var","n":"b"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"b"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"ge","a":{"k":"var","n":"c"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"c"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"lt","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},
      {"k":"lt","a":{"k":"var","n":"b"},"b":{"k":"var","n":"c"}},
      {"k":"lt","a":{"k":"var","n":"c"},"b":{"k":"var","n":"a"}}
    ],
    "goal": {"k":"eq","a":{"k":"var","n":"a"},"b":{"k":"int","v":"77"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[6,"1"],[7,"1"],[8,"1"]]}}}
  }]
}"#,
        ),
        (
            "fn_u8_eq300",
            "fn u8_over(x: u8) -> u8 requires x == 300 ensures result == 0 { x } proof { omega }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "fn_u8_eq300.fl",
  "vcs": [{
    "kind": "fn",
    "item": "u8_over",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"255"}},
      {"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"int","v":"300"}}
    ],
    "goal": {"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[1,"1"],[2,"-1"]]}}}
  }]
}"#,
        ),
        (
            "fn_u8_gt200_lt100",
            "fn u8_bad(x: u8) -> u8 requires x > 200 && x < 100 ensures result == 0 { x } proof { omega }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "fn_u8_gt200_lt100.fl",
  "vcs": [{
    "kind": "fn",
    "item": "u8_bad",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"255"}},
      {"k":"and","fs":[
        {"k":"gt","a":{"k":"var","n":"x"},"b":{"k":"int","v":"200"}},
        {"k":"lt","a":{"k":"var","n":"x"},"b":{"k":"int","v":"100"}}
      ]}
    ],
    "goal": {"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}}
  }]
}"#,
        ),
        (
            "fn_len_plus_1_eq_0",
            "fn len_neg(a: Slice<u64>) -> u64 requires a.len + 1 == 0 ensures result == 77 { 0 } proof { omega }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "fn_len_plus_1_eq_0.fl",
  "vcs": [{
    "kind": "fn",
    "item": "len_neg",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {"a": ["0", "18446744073709551615"]},
    "hyps": [
      {"k":"ge","a":{"k":"len","a":"a"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"len","a":"a"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"eq","a":{"k":"add","a":{"k":"len","a":"a"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}}
    ],
    "goal": {"k":"eq","a":{"k":"int","v":"0"},"b":{"k":"int","v":"77"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[2,"1"]]}}}
  }]
}"#,
        ),
        (
            "method_u8_eq300",
            "struct Box8 { x: u8 }\nimpl Box8 { fn m(self) -> u64 requires self.x == 300 ensures result == 77 { 0 } proof { omega } }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "method_u8_eq300.fl",
  "vcs": [{
    "kind": "fn",
    "item": "Box8::m",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"self__f_x"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"self__f_x"},"b":{"k":"int","v":"255"}},
      {"k":"eq","a":{"k":"var","n":"self__f_x"},"b":{"k":"int","v":"300"}}
    ],
    "goal": {"k":"eq","a":{"k":"int","v":"0"},"b":{"k":"int","v":"77"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[1,"1"],[2,"-1"]]}}}
  }]
}"#,
        ),
        (
            "theorem_gt5_lt3",
            "theorem bad_thm(n: u64) requires n > 5 requires n < 3 ensures n == 77 { omega }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "theorem_gt5_lt3.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "bad_thm",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"n"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"n"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"gt","a":{"k":"var","n":"n"},"b":{"k":"int","v":"5"}},
      {"k":"lt","a":{"k":"var","n":"n"},"b":{"k":"int","v":"3"}}
    ],
    "goal": {"k":"eq","a":{"k":"var","n":"n"},"b":{"k":"int","v":"77"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}}
  }]
}"#,
        ),
        (
            "lemma_cycle_abc",
            "lemma bad_lem(a: u64, b: u64, c: u64) requires a < b requires b < c requires c < a ensures a == 77 { omega }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "lemma_cycle_abc.fl",
  "vcs": [{
    "kind": "lemma",
    "item": "bad_lem",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"a"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"a"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"ge","a":{"k":"var","n":"b"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"b"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"ge","a":{"k":"var","n":"c"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"c"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"lt","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},
      {"k":"lt","a":{"k":"var","n":"b"},"b":{"k":"var","n":"c"}},
      {"k":"lt","a":{"k":"var","n":"c"},"b":{"k":"var","n":"a"}}
    ],
    "goal": {"k":"eq","a":{"k":"var","n":"a"},"b":{"k":"int","v":"77"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[6,"1"],[7,"1"],[8,"1"]]}}}
  }]
}"#,
        ),
    ];

    for (tag, src, trace) in cases {
        let sp = d.join(format!("{tag}.fl"));
        let tr = d.join(format!("{tag}.json"));
        std::fs::write(&sp, src).unwrap();
        std::fs::write(&tr, trace).unwrap();

        // Confirm the forged trace IS a valid Farkas certificate on its own (`UNBOUND OK`),
        // proving that rejection under `--source` comes specifically from independent
        // contradictory-`requires` detection!
        let unbound = Command::new(checker_bin()).arg(&tr).output().unwrap();
        assert!(
            unbound.status.success(),
            "[{tag}] forged vacuous trace should pass unbound Farkas check:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&unbound.stdout),
            String::from_utf8_lossy(&unbound.stderr)
        );

        let bound = Command::new(checker_bin())
            .args(["--source", sp.to_str().unwrap(), tr.to_str().unwrap()])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&bound.stdout),
            String::from_utf8_lossy(&bound.stderr)
        );
        assert!(
            !bound.status.success() && comb.contains("contradictory `requires`"),
            "[{tag}] expected `--source` to reject contradictory requires on forged trace:\n{comb}"
        );
    }

    // Positive + undecidable warning controls directly in standalone checker:
    let sat_src = d.join("sat.fl");
    let sat_tr = d.join("sat.json");
    std::fs::write(
        &sat_src,
        "theorem ok_t(n: u64) requires n < 100 ensures n <= 100 { omega }\n",
    )
    .unwrap();
    std::fs::write(
        &sat_tr,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "sat.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "ok_t",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"n"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"n"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"lt","a":{"k":"var","n":"n"},"b":{"k":"int","v":"100"}}
    ],
    "goal": {"k":"le","a":{"k":"var","n":"n"},"b":{"k":"int","v":"100"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}}
  }]
}"#,
    )
    .unwrap();
    let sat_out = Command::new(checker_bin())
        .args(["--source", sat_src.to_str().unwrap(), sat_tr.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        sat_out.status.success() && !String::from_utf8_lossy(&sat_out.stderr).contains("warning"),
        "expected clean OK without warnings on satisfiable requires:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&sat_out.stdout),
        String::from_utf8_lossy(&sat_out.stderr)
    );

    let undec_src = d.join("undec.fl");
    let undec_tr = d.join("undec.json");
    std::fs::write(
        &undec_src,
        "theorem nl_t(x: u64) requires x * x == 2 ensures x >= 0 { omega }\n",
    )
    .unwrap();
    std::fs::write(
        &undec_tr,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "undec.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "nl_t",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"eq","a":{"k":"mul","a":{"k":"var","n":"x"},"b":{"k":"var","n":"x"}},"b":{"k":"int","v":"2"}}
    ],
    "goal": {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}
  }]
}"#,
    )
    .unwrap();
    let undec_out = Command::new(checker_bin())
        .args(["--source", undec_src.to_str().unwrap(), undec_tr.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        undec_out.status.success()
            && String::from_utf8_lossy(&undec_out.stderr).contains("warning:")
            && String::from_utf8_lossy(&undec_out.stderr).contains("nl_t"),
        "expected OK with warning on undecidable nonlinear requires:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&undec_out.stdout),
        String::from_utf8_lossy(&undec_out.stderr)
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_forged_item3_nested_while_proofs_without_compiler() {
    // Standalone checker regression: forged traces for unsound nested-`while` programs
    // (scalar mutation, `inout` scalar call, struct field write, `inout` struct call,
    // `Buf` index write, `inout Buf` call losing elem or len, inner loop breaking outer
    // loop counter/termination, missing `decreases`, non-decreasing `decreases`) MUST be
    // rejected directly by `flint-check-proof --source` with zero compiler involvement.
    let d = tmp_dir("item3_nested_while");
    let tr_bad = d.join("forged_bad.json");
    std::fs::write(
        &tr_bad,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad.fl",
  "vcs": [{
    "kind": "fn",
    "item": "bad",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#,
    )
    .unwrap();

    let tr_pair = d.join("forged_pair.json");
    std::fs::write(
        &tr_pair,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad.fl",
  "vcs": [
    {
      "kind": "fn",
      "item": "helper",
      "obligation": "entry_and_postcondition",
      "arr_bounds": {},
      "hyps": [],
      "goal": {"k": "T"},
      "proof": {"k": "true"}
    },
    {
      "kind": "fn",
      "item": "bad",
      "obligation": "entry_and_postcondition",
      "arr_bounds": {},
      "hyps": [],
      "goal": {"k": "T"},
      "proof": {"k": "true"}
    }
  ]
}"#,
    )
    .unwrap();

    let cases: &[(&str, bool, &str)] = &[
        (
            "nested_scalar_assign_stale_x",
            false,
            "fn bad(n: usize, m: usize) -> u64 ensures result == 5 {\n  let mut x: u64 = 5\n  let mut i: usize = 0\n  while i < n invariant i <= n decreases n - i {\n    let mut j: usize = 0\n    while j < m invariant j <= m decreases m - j { if x < 1000 { x = x + 1 }\n j = j + 1 }\n    i = i + 1\n  }\n  x\n} proof { omega }\n",
        ),
        (
            "nested_inout_scalar_call_stale_x",
            true,
            "fn helper(inout x: u64) ensures x >= 0 { if x < 1000 { x = x + 1 } } proof { omega }\nfn bad(n: usize, m: usize) -> u64 ensures result == 5 {\n  let mut x: u64 = 5\n  let mut i: usize = 0\n  while i < n invariant i <= n decreases n - i {\n    let mut j: usize = 0\n    while j < m invariant j <= m decreases m - j { helper(inout x)\n j = j + 1 }\n    i = i + 1\n  }\n  x\n} proof { omega }\n",
        ),
        (
            "nested_struct_field_write_stale",
            false,
            "struct Pair { a: u64, b: u64 }\nfn bad(n: usize, m: usize) -> u64 ensures result == 1 {\n  let mut p: Pair = Pair { a: 1, b: 2 }\n  let mut i: usize = 0\n  while i < n invariant i <= n decreases n - i {\n    let mut j: usize = 0\n    while j < m invariant j <= m decreases m - j { p.a = 9\n j = j + 1 }\n    i = i + 1\n  }\n  p.a\n} proof { omega }\n",
        ),
        (
            "nested_inout_struct_call_stale",
            true,
            "struct Pair { a: u64, b: u64 }\nfn helper(inout p: Pair) ensures p.a == 9 { p.a = 9 } proof { omega }\nfn bad(n: usize, m: usize) -> u64 ensures result == 1 {\n  let mut p: Pair = Pair { a: 1, b: 2 }\n  let mut i: usize = 0\n  while i < n invariant i <= n decreases n - i {\n    let mut j: usize = 0\n    while j < m invariant j <= m decreases m - j { helper(inout p)\n j = j + 1 }\n    i = i + 1\n  }\n  p.a\n} proof { omega }\n",
        ),
        (
            "nested_buf_index_write_stale_elem",
            false,
            "fn bad(inout b: Buf<u64>, n: usize, m: usize) requires b.len == 4 && m <= 4 && b[0] == 1 ensures b[0] == 1 {\n  let mut i: usize = 0\n  while i < n invariant i <= n invariant b.len == 4 decreases n - i {\n    let mut j: usize = 0\n    while j < m invariant j <= m invariant b.len == 4 decreases m - j { b[j] = 9\n j = j + 1 }\n    i = i + 1\n  }\n} proof { omega }\n",
        ),
        (
            "nested_inout_buf_call_stale_elem",
            true,
            "fn helper(inout b: Buf<u64>) ensures b.len >= 0 { if b.len > 0 { b[0] = 9 } } proof { omega }\nfn bad(inout b: Buf<u64>, n: usize, m: usize) requires b.len == 4 && b[0] == 1 ensures b.len >= 1 => b[0] == 1 {\n  let mut i: usize = 0\n  while i < n invariant i <= n decreases n - i {\n    let mut j: usize = 0\n    while j < m invariant j <= m decreases m - j { helper(inout b)\n j = j + 1 }\n    i = i + 1\n  }\n} proof { omega }\n",
        ),
        (
            "nested_inout_buf_call_stale_len",
            true,
            "fn helper(inout b: Buf<u64>) ensures b.len >= 0 { if b.len > 0 { b[0] = 9 } } proof { omega }\nfn bad(inout b: Buf<u64>, n: usize, m: usize) requires b.len == 4 ensures b.len == 4 {\n  let mut i: usize = 0\n  while i < n invariant i <= n decreases n - i {\n    let mut j: usize = 0\n    while j < m invariant j <= m decreases m - j { helper(inout b)\n j = j + 1 }\n    i = i + 1\n  }\n} proof { omega }\n",
        ),
        (
            "nested_inner_breaks_outer_counter",
            false,
            "fn bad(n: usize, m: usize) -> usize ensures result == n {\n  let mut i: usize = 0\n  while i < n invariant i <= n decreases n - i {\n    let mut j: usize = 0\n    while j < m invariant j <= m invariant i <= n decreases m - j { i = 0\n j = j + 1 }\n    if i < n { i = i + 1 }\n  }\n  i\n} proof { omega }\n",
        ),
        (
            "nested_inner_missing_decreases",
            false,
            "fn bad(n: usize, m: usize) -> usize ensures result == n {\n  let mut i: usize = 0\n  while i < n invariant i <= n decreases n - i {\n    let mut j: usize = 0\n    while j < m invariant j <= m { j = j + 1 }\n    i = i + 1\n  }\n  i\n} proof { omega }\n",
        ),
        (
            "nested_inner_non_decreasing_metric",
            false,
            "fn bad(n: usize, m: usize) -> usize ensures result == n {\n  let mut i: usize = 0\n  while i < n invariant i <= n decreases n - i {\n    let mut j: usize = 0\n    while j < m invariant j <= m decreases j { j = j + 1 }\n    i = i + 1\n  }\n  i\n} proof { omega }\n",
        ),
    ];

    for (tag, has_helper, src) in cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        let tr = if *has_helper { &tr_pair } else { &tr_bad };
        let out = Command::new(checker_bin())
            .args(["--source", sp.to_str().unwrap(), tr.to_str().unwrap()])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "checker unexpectedly accepted forged nested-while trace `{tag}`:\n{comb}"
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_unproven_termination_deps_under_strict_termination() {
    // Standalone checker test (zero compiler involvement):
    // Verifies that `flint-check-proof --source --strict-termination` independently rejects
    // direct, transitive, multi-hop unproven, method, and `sorry`-bearing callees, while
    // accepting fully proven call chains (including pure modeled built-ins and `spec fn`s).
    let d = tmp_dir("item4_term_deps");

    // Valid trace for `fn f(x: u64) -> u64 ensures result == x { ... } proof { omega }`
    // Note: `check_callgraph_and_termination` runs BEFORE VC matching, so `--strict-termination`
    // rejects immediately with the exact unproven callee list even on an empty/stub VC!
    let stub_tr = d.join("stub.json");
    std::fs::write(
        &stub_tr,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "stub.fl",
  "vcs": [{
    "kind": "fn",
    "item": "f",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#,
    )
    .unwrap();

    // 1. `--strict-termination` without `--source` must fail cleanly.
    let no_src = Command::new(checker_bin())
        .args(["--strict-termination", stub_tr.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !no_src.status.success(),
        "--strict-termination without --source must fail"
    );

    // 2. Negative cases: each must fail under `--source --strict-termination` naming the exact unproven callee(s).
    let neg_cases: &[(&str, &str, &str)] = &[
        (
            "direct_unproven",
            "fn h(x: u64) -> u64 { while true {} x }\nfn f(x: u64) -> u64 ensures result == x { let _ = h(x); x } proof { omega }\n",
            "h",
        ),
        (
            "transitive_verified_to_unproven",
            "fn h(x: u64) -> u64 { while true {} x }\nfn g(x: u64) -> u64 ensures result == x { let _ = h(x); x } proof { omega }\nfn f(x: u64) -> u64 ensures result == x { g(x) } proof { omega }\n",
            "h",
        ),
        (
            "multihop_unproven_chain",
            "fn h2(x: u64) -> u64 { while true {} x }\nfn h1(x: u64) -> u64 { h2(x) }\nfn f(x: u64) -> u64 ensures result == x { let _ = h1(x); x } proof { omega }\n",
            "h1, h2",
        ),
        (
            "unproven_method_call",
            "struct S { v: u64 }\nimpl S { fn unproven_m(self) -> u64 { while true {} self.v } }\nfn f(s: S) -> u64 ensures result == s.v { let _ = s.unproven_m(); s.v } proof { omega }\n",
            "S::unproven_m",
        ),
        (
            "sorry_bearing_callee",
            "fn g(x: u64) -> u64 ensures result == x { while true {} x } proof { sorry }\nfn f(x: u64) -> u64 ensures result == x { g(x) } proof { omega }\n",
            "g",
        ),
    ];

    for (tag, src, expected_dep) in neg_cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                stub_tr.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success()
                && comb.contains("depends on unproven function(s) for termination")
                && comb.contains(expected_dep),
            "checker failed to reject `{tag}` with `{expected_dep}` under --strict-termination:\n{comb}"
        );
    }

    // 3. Positive control: fully proven chain (`f -> g`, both `proof { omega }`) plus `spec fn`
    //    and pure built-in `min` must NOT trigger a termination dependency error.
    let ok_src = d.join("ok_proven_chain.fl");
    std::fs::write(
        &ok_src,
        "spec fn id_s(x: u64) -> u64 { x }\nfn g(x: u64) -> u64 ensures result == x { x } proof { omega }\nfn f(x: u64) -> u64 ensures result == id_s(x) { let a = g(x); let _ = min(a, x); a } proof { omega }\n",
    )
    .unwrap();
    let ok_out = Command::new(checker_bin())
        .args([
            "--source",
            ok_src.to_str().unwrap(),
            "--strict-termination",
            stub_tr.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let ok_comb = format!(
        "{}{}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );
    assert!(
        !ok_comb.contains("depends on unproven function(s) for termination"),
        "checker falsely flagged fully proven call chain under --strict-termination:\n{ok_comb}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_forged_item5_spec_fn_traces_without_compiler() {
    // Standalone checker test (zero compiler involvement):
    // Independently verifies that `flint-check-proof --source --strict-termination` rejects
    // forged traces for ill-founded recursive `spec fn`s, missing/invalid `decreases`,
    // mutual cycles, circular headers, contradictory `requires`, overflow/OOB inside `spec fn`,
    // unproved callee `requires`, and forged `spec_termination`/`spec_safety` VCs.
    let d = tmp_dir("item5_spec_fn");

    let stub_tr = d.join("forged.json");
    std::fs::write(
        &stub_tr,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad.fl",
  "vcs": [{
    "kind": "fn",
    "item": "claim",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#,
    )
    .unwrap();

    let parse_or_vc_reject_cases: &[(&str, &str)] = &[
        (
            "rec_no_decreases",
            "spec fn f(n: u64) -> u64 { f(n) + 1 }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "rec_non_decreasing",
            "spec fn f(n: u64) -> u64 decreases n { f(n) + 1 }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "rec_increasing_call",
            "spec fn f(n: u64) -> u64 requires n < 100 decreases n { if n == 0 { 0 } else { f(n + 1) } }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "rec_negative_decreases",
            "spec fn f(n: i64) -> i64 requires n >= 1 decreases -n { if n <= 0 { 0 } else { f(n - 1) } }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "mutual_no_decreases",
            "spec fn a(n: u64) -> u64 { if n == 0 { 0 } else { b(n - 1) } }\nspec fn b(n: u64) -> u64 { if n == 0 { 0 } else { a(n - 1) } }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "circular_header",
            "spec fn evil(n: u64) -> u64 requires evil(n) == 0 decreases n { 0 }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "contradictory_spec_requires",
            "spec fn vac(n: u64) -> u64 requires n < 5 && n > 10 { n + n }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "overflow_spec_missing_vc",
            "spec fn bad_add(n: u64) -> u64 { n + n }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "unproved_spec_requires_missing_vc",
            "spec fn twice(n: u64) -> u64 requires n < 100 { n + n }\nfn claim(n: u64) -> u64 requires twice(n) < 200 ensures result == n { n } proof { omega }\n",
        ),
    ];

    for (tag, src) in parse_or_vc_reject_cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                stub_tr.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "checker UNSOUNDLY accepted forged trace for `{tag}`:\n{comb}"
        );
    }

    // Forged trace with a bogus `spec_termination` VC claiming `T` for `f(n) = f(n) + 1`:
    // MUST be rejected because regenerated `spec_termination` goal is `n >= 0 && n < n`, not `T`!
    let forged_term_src = d.join("forged_term.fl");
    std::fs::write(
        &forged_term_src,
        "spec fn f(n: u64) -> u64 decreases n { f(n) + 1 }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\n",
    )
    .unwrap();
    let forged_term_tr = d.join("forged_term.json");
    std::fs::write(
        &forged_term_tr,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "forged_term.fl",
  "vcs": [
    {
      "kind": "spec",
      "item": "f",
      "obligation": "spec_termination",
      "arr_bounds": {},
      "hyps": [],
      "goal": {"k": "T"},
      "proof": {"k": "true"}
    },
    {
      "kind": "spec",
      "item": "f",
      "obligation": "spec_safety",
      "arr_bounds": {},
      "hyps": [],
      "goal": {"k": "T"},
      "proof": {"k": "true"}
    },
    {
      "kind": "fn",
      "item": "claim",
      "obligation": "entry_and_postcondition",
      "arr_bounds": {},
      "hyps": [],
      "goal": {"k": "eq", "a": {"k": "int", "v": "0"}, "b": {"k": "int", "v": "0"}},
      "proof": {"k": "true"}
    }
  ]
}"#,
    )
    .unwrap();
    let out = Command::new(checker_bin())
        .args([
            "--source",
            forged_term_src.to_str().unwrap(),
            "--strict-termination",
            forged_term_tr.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let comb = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success() && comb.contains("source-binding FAIL"),
        "checker UNSOUNDLY accepted forged spec_termination VC:\n{comb}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn rejects_forged_item6_nonlinear_axioms_and_unbounded_overflow() {
    let d = tmp_dir("item6_nl");

    // 1. Forged `poly_eq` claiming `(a + c) * b == a * b + c` (missing `* b` on `c`)
    let bad_poly_distrib = r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad_poly.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "bad_poly_distrib",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k":"eq","a":{"k":"mul","a":{"k":"add","a":{"k":"var","n":"a"},"b":{"k":"var","n":"c"}},"b":{"k":"var","n":"b"}},"b":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"var","n":"c"}}},
    "proof": {"k":"refute","tree":{"k":"ne_ref","ax":[
      {"k":"poly_eq","lhs":{"k":"mul","a":{"k":"add","a":{"k":"var","n":"a"},"b":{"k":"var","n":"c"}},"b":{"k":"var","n":"b"}},"rhs":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"var","n":"c"}}}
    ],"x":{"k":"mul","a":{"k":"add","a":{"k":"var","n":"a"},"b":{"k":"var","n":"c"}},"b":{"k":"var","n":"b"}},"y":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"var","n":"c"}},"lt":{"k":"farkas","terms":[[0,"-1"],[1,"1"]]},"gt":{"k":"farkas","terms":[[0,"1"],[1,"1"]]}}}
  }]
}"#;

    // 2. Forged `poly_eq` claiming `(a - c) * b == a * b + c * b` (wrong sign)
    let bad_poly_sign = r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad_sign.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "bad_poly_sign",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k":"eq","a":{"k":"mul","a":{"k":"sub","a":{"k":"var","n":"a"},"b":{"k":"var","n":"c"}},"b":{"k":"var","n":"b"}},"b":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"mul","a":{"k":"var","n":"c"},"b":{"k":"var","n":"b"}}}},
    "proof": {"k":"refute","tree":{"k":"ne_ref","ax":[
      {"k":"poly_eq","lhs":{"k":"mul","a":{"k":"sub","a":{"k":"var","n":"a"},"b":{"k":"var","n":"c"}},"b":{"k":"var","n":"b"}},"rhs":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"mul","a":{"k":"var","n":"c"},"b":{"k":"var","n":"b"}}}}
    ],"x":{"k":"mul","a":{"k":"sub","a":{"k":"var","n":"a"},"b":{"k":"var","n":"c"}},"b":{"k":"var","n":"b"}},"y":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"mul","a":{"k":"var","n":"c"},"b":{"k":"var","n":"b"}}},"lt":{"k":"farkas","terms":[[0,"-1"],[1,"1"]]},"gt":{"k":"farkas","terms":[[0,"1"],[1,"1"]]}}}
  }]
}"#;

    // 3. Forged `dm_exact` claiming `(a * b + 1) % b == 0` with wrong quotient `q = a`
    let bad_dm_exact_rem = r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad_dm.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "bad_dm_rem",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [{"k":"ge","a":{"k":"var","n":"b"},"b":{"k":"int","v":"2"}}],
    "goal": {"k":"eq","a":{"k":"rem","a":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"int","v":"1"}},"b":{"k":"var","n":"b"}},"b":{"k":"int","v":"0"}},
    "proof": {"k":"refute","tree":{"k":"ne_ref","ax":[
      {"k":"dm_exact","n":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"int","v":"1"}},"d":{"k":"var","n":"b"},"q":{"k":"var","n":"a"},"dp":{"k":"farkas","terms":[[0,"1"],[1,"1"]]},"eq":[{"k":"farkas","terms":[[1,"1"]]},{"k":"farkas","terms":[[1,"1"]]}]}
    ],"x":{"k":"rem","a":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"int","v":"1"}},"b":{"k":"var","n":"b"}},"y":{"k":"int","v":"0"},"lt":{"k":"farkas","terms":[[2,"-1"],[3,"1"]]},"gt":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}}
  }]
}"#;

    // 4. Forged `dm_exact` missing `b >= 1` (`b == 0` or `b == -2`)
    let bad_dm_exact_zero_b = r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad_dm_b0.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "bad_dm_b0",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [{"k":"eq","a":{"k":"var","n":"b"},"b":{"k":"int","v":"0"}}],
    "goal": {"k":"eq","a":{"k":"rem","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"var","n":"b"}},"b":{"k":"int","v":"0"}},
    "proof": {"k":"refute","tree":{"k":"ne_ref","ax":[
      {"k":"dm_exact","n":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"d":{"k":"var","n":"b"},"q":{"k":"var","n":"a"},"dp":{"k":"farkas","terms":[[0,"1"],[1,"1"]]},"eq":[{"k":"farkas","terms":[[1,"1"]]},{"k":"farkas","terms":[[1,"1"]]}]}
    ],"x":{"k":"rem","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"var","n":"b"}},"y":{"k":"int","v":"0"},"lt":{"k":"farkas","terms":[[2,"-1"],[3,"1"]]},"gt":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}}
  }]
}"#;

    // 5. Forged `dm_exact` on negative non-multiple `(-7) % 4 == 1`
    let bad_dm_exact_neg = r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad_dm_neg.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "bad_dm_neg",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [{"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"int","v":"-7"}}],
    "goal": {"k":"eq","a":{"k":"rem","a":{"k":"var","n":"x"},"b":{"k":"int","v":"4"}},"b":{"k":"int","v":"1"}},
    "proof": {"k":"refute","tree":{"k":"ne_ref","ax":[
      {"k":"dm_exact","n":{"k":"var","n":"x"},"d":{"k":"int","v":"4"},"q":{"k":"int","v":"-2"},"dp":{"k":"farkas","terms":[[1,"1"]]},"eq":[{"k":"farkas","terms":[[0,"1"],[1,"1"]]},{"k":"farkas","terms":[[0,"-1"],[1,"1"]]}]}
    ],"x":{"k":"rem","a":{"k":"var","n":"x"},"b":{"k":"int","v":"4"}},"y":{"k":"int","v":"1"},"lt":{"k":"farkas","terms":[[2,"-1"],[3,"1"]]},"gt":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}}
  }]
}"#;

    // 6. Forged `m_bounds` claiming inverted interval (`la = 10 > ua = 5`)
    let bad_m_bounds_inv = r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad_mb.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "bad_mb",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"a"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"a"},"b":{"k":"int","v":"1000"}},
      {"k":"ge","a":{"k":"var","n":"b"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"b"},"b":{"k":"int","v":"1000"}}
    ],
    "goal": {"k":"le","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"int","v":"50"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[
      {"k":"m_bounds","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"},"la":"10","ua":"5","lb":"0","ub":"10","p1":{"k":"farkas","terms":[[0,"1"],[5,"1"]]},"p2":{"k":"farkas","terms":[[1,"1"],[5,"1"]]},"p3":{"k":"farkas","terms":[[2,"1"],[5,"1"]]},"p4":{"k":"farkas","terms":[[3,"1"],[5,"1"]]}}
    ],"p":{"k":"farkas","terms":[[4,"1"],[6,"1"]]}}}
  }]
}"#;

    for (tag, json) in [
        ("bad_poly_distrib", bad_poly_distrib),
        ("bad_poly_sign", bad_poly_sign),
        ("bad_dm_exact_rem", bad_dm_exact_rem),
        ("bad_dm_exact_zero_b", bad_dm_exact_zero_b),
        ("bad_dm_exact_neg", bad_dm_exact_neg),
        ("bad_m_bounds_inv", bad_m_bounds_inv),
    ] {
        let p = d.join(format!("{tag}.json"));
        std::fs::write(&p, json).unwrap();
        let out = Command::new(checker_bin()).arg(&p).output().unwrap();
        assert!(
            !out.status.success(),
            "forged nonlinear axiom `{tag}` MUST be rejected by flint-check-proof:\n{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 7. Source-binding rejection: a trace that validly proves ONLY the mathematical identity `"goal"`
    //    via `poly_eq` / `dm_exact` for an UNBOUNDED `u64` theorem (omitting `"ensures_safety"`)
    //    MUST be rejected under `--source`!
    let unb_cases: &[(&str, &str, &str)] = &[
        (
            "unb_distrib",
            "theorem t_distrib(a: u64, b: u64, c: u64) ensures (a + c) * b == a * b + c * b { omega }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "unb_distrib.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "t_distrib",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"a"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"a"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"ge","a":{"k":"var","n":"b"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"b"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"ge","a":{"k":"var","n":"c"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"c"},"b":{"k":"int","v":"18446744073709551615"}}
    ],
    "goal": {"k":"eq","a":{"k":"mul","a":{"k":"add","a":{"k":"var","n":"a"},"b":{"k":"var","n":"c"}},"b":{"k":"var","n":"b"}},"b":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"mul","a":{"k":"var","n":"c"},"b":{"k":"var","n":"b"}}}},
    "proof": {"k":"refute","tree":{"k":"ne_ref","ax":[
      {"k":"poly_eq","lhs":{"k":"mul","a":{"k":"add","a":{"k":"var","n":"a"},"b":{"k":"var","n":"c"}},"b":{"k":"var","n":"b"}},"rhs":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"mul","a":{"k":"var","n":"c"},"b":{"k":"var","n":"b"}}}}
    ],"x":{"k":"mul","a":{"k":"add","a":{"k":"var","n":"a"},"b":{"k":"var","n":"c"}},"b":{"k":"var","n":"b"}},"y":{"k":"add","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"mul","a":{"k":"var","n":"c"},"b":{"k":"var","n":"b"}}},"lt":{"k":"farkas","terms":[[6,"-1"],[7,"1"]]},"gt":{"k":"farkas","terms":[[6,"1"],[7,"1"]]}}}
  }]
}"#,
        ),
        (
            "unb_assoc",
            "theorem t_assoc(a: u64, b: u64, c: u64) ensures (a * b) * c == a * (b * c) { omega }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "unb_assoc.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "t_assoc",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"a"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"a"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"ge","a":{"k":"var","n":"b"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"b"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"ge","a":{"k":"var","n":"c"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"c"},"b":{"k":"int","v":"18446744073709551615"}}
    ],
    "goal": {"k":"eq","a":{"k":"mul","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"var","n":"c"}},"b":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"mul","a":{"k":"var","n":"b"},"b":{"k":"var","n":"c"}}}},
    "proof": {"k":"refute","tree":{"k":"ne_ref","ax":[
      {"k":"poly_eq","lhs":{"k":"mul","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"var","n":"c"}},"rhs":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"mul","a":{"k":"var","n":"b"},"b":{"k":"var","n":"c"}}}}
    ],"x":{"k":"mul","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"var","n":"c"}},"y":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"mul","a":{"k":"var","n":"b"},"b":{"k":"var","n":"c"}}},"lt":{"k":"farkas","terms":[[6,"-1"],[7,"1"]]},"gt":{"k":"farkas","terms":[[6,"1"],[7,"1"]]}}}
  }]
}"#,
        ),
        (
            "unb_mod",
            "theorem t_mod(a: u64, b: u64) requires b >= 1 ensures (a * b) % b == 0 { omega }\n",
            r#"{
  "format": "flint-proof-trace-v1",
  "source": "unb_mod.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "t_mod",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"a"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"a"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"ge","a":{"k":"var","n":"b"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"b"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"ge","a":{"k":"var","n":"b"},"b":{"k":"int","v":"1"}}
    ],
    "goal": {"k":"eq","a":{"k":"rem","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"var","n":"b"}},"b":{"k":"int","v":"0"}},
    "proof": {"k":"refute","tree":{"k":"ne_ref","ax":[
      {"k":"dm_exact","n":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"d":{"k":"var","n":"b"},"q":{"k":"var","n":"a"},"dp":{"k":"farkas","terms":[[4,"1"],[5,"1"]]},"eq":[{"k":"farkas","terms":[[5,"1"]]},{"k":"farkas","terms":[[5,"1"]]}]}
    ],"x":{"k":"rem","a":{"k":"mul","a":{"k":"var","n":"a"},"b":{"k":"var","n":"b"}},"b":{"k":"var","n":"b"}},"y":{"k":"int","v":"0"},"lt":{"k":"farkas","terms":[[6,"-1"],[7,"1"]]},"gt":{"k":"farkas","terms":[[6,"1"],[7,"1"]]}}}
  }]
}"#,
        ),
    ];

    for (tag, src, trace_json) in unb_cases {
        let sp = d.join(format!("{tag}.fl"));
        let tp = d.join(format!("{tag}.json"));
        std::fs::write(&sp, src).unwrap();
        std::fs::write(&tp, trace_json).unwrap();
        // Sanity: the trace itself is internally valid (demonstrating the proof rule works)
        let standalone = Command::new(checker_bin()).arg(&tp).output().unwrap();
        assert!(
            standalone.status.success(),
            "sanity: `{tag}` standalone mathematical proof should check:\n{}{}",
            String::from_utf8_lossy(&standalone.stdout),
            String::from_utf8_lossy(&standalone.stderr)
        );
        // Under `--source`, missing `ensures_safety` MUST be rejected!
        let bound = Command::new(checker_bin())
            .args(["--source", sp.to_str().unwrap(), tp.to_str().unwrap()])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&bound.stdout),
            String::from_utf8_lossy(&bound.stderr)
        );
        assert!(
            !bound.status.success() && comb.contains("ensures_safety"),
            "checker MUST reject unbounded `{tag}` missing `ensures_safety` under --source:\n{comb}"
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn rejects_exists_elim_non_fresh_skolem() {
    // Forged trace aliases Skolem variable `x` with existing free variable `x` in hyps/goal
    // to falsely prove `x == 5` from `exists k in 0..10: k == 5`.
    let d = tmp_dir("exists_nonfresh_sk");
    let p = d.join("nonfresh.json");
    let trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "nf.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "nonfresh",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"exists","v":"k","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"10"},"body":{"k":"eq","a":{"k":"var","n":"k"},"b":{"k":"int","v":"5"}}}
    ],
    "goal": {"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"int","v":"5"}},
    "proof": {
      "k": "refute",
      "tree": {
        "k": "exists_elim",
        "f": {"k":"exists","v":"k","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"10"},"body":{"k":"eq","a":{"k":"var","n":"k"},"b":{"k":"int","v":"5"}}},
        "sk": "x",
        "sub": {
          "k": "ne_ref",
          "ax": [],
          "x": {"k":"var","n":"x"},
          "y": {"k":"int","v":"5"},
          "lt": {"k":"farkas","terms":[[2,"-1"]]},
          "gt": {"k":"farkas","terms":[[2,"1"]]}
        }
      }
    }
  }]
}"#;
    std::fs::write(&p, trace).unwrap();
    let out = Command::new(checker_bin()).arg(&p).output().unwrap();
    let err = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !out.status.success() && err.contains("not fresh"),
        "non-fresh exists_elim Skolem variable must be rejected: {err}"
    );
}

#[test]
fn rejects_intro_exists_oob_wrong_and_empty_witnesses() {
    let d = tmp_dir("intro_exists_bad");

    // 1. Out-of-bounds witness `w = 10` for `exists k in 0..10: true`
    let p_oob = d.join("oob.json");
    let tr_oob = r#"{
  "format": "flint-proof-trace-v1",
  "source": "oob.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "oob",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k":"exists","v":"k","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"10"},"body":{"k":"T"}},
    "proof": {
      "k": "intro_exists",
      "w": {"k":"int","v":"10"},
      "sub": {"k": "true"}
    }
  }]
}"#;
    std::fs::write(&p_oob, tr_oob).unwrap();
    let out1 = Command::new(checker_bin()).arg(&p_oob).output().unwrap();
    assert!(!out1.status.success(), "out-of-range intro_exists witness must be rejected");

    // 2. Wrong witness `w = 6` for `exists k in 0..10: k == 7`
    let p_wrong = d.join("wrong.json");
    let tr_wrong = r#"{
  "format": "flint-proof-trace-v1",
  "source": "wrong.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "wrong",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k":"exists","v":"k","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"10"},"body":{"k":"eq","a":{"k":"var","n":"k"},"b":{"k":"int","v":"7"}}},
    "proof": {
      "k": "intro_exists",
      "w": {"k":"int","v":"6"},
      "sub": {"k": "true"}
    }
  }]
}"#;
    std::fs::write(&p_wrong, tr_wrong).unwrap();
    let out2 = Command::new(checker_bin()).arg(&p_wrong).output().unwrap();
    assert!(!out2.status.success(), "wrong intro_exists witness must be rejected");

    // 3. Empty range `exists k in 5..5: true`
    let p_empty = d.join("empty.json");
    let tr_empty = r#"{
  "format": "flint-proof-trace-v1",
  "source": "empty.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "empty",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k":"exists","v":"k","lo":{"k":"int","v":"5"},"hi":{"k":"int","v":"5"},"body":{"k":"T"}},
    "proof": {
      "k": "intro_exists",
      "w": {"k":"int","v":"5"},
      "sub": {"k": "true"}
    }
  }]
}"#;
    std::fs::write(&p_empty, tr_empty).unwrap();
    let out3 = Command::new(checker_bin()).arg(&p_empty).output().unwrap();
    assert!(!out3.status.success(), "empty-range intro_exists must be rejected");

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn rejects_exists_subst_variable_capture() {
    // Goal: `exists x in 0..10: exists y in 0..2: x == y` under hyp `y == 9`.
    // A naive non-capture-avoiding substitution of `x := y` into `exists y in 0..2: x == y`
    // would turn it into `exists y in 0..2: y == y` (trivially true with `y := 0`),
    // even though `x = 9` has NO `y in 0..2` with `9 == y`!
    let d = tmp_dir("exists_capture");
    let p = d.join("cap.json");
    let trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "cap.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "cap",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"eq","a":{"k":"var","n":"y"},"b":{"k":"int","v":"9"}}
    ],
    "goal": {
      "k":"exists","v":"x","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"10"},
      "body": {
        "k":"exists","v":"y","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"2"},
        "body": {"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"var","n":"y"}}
      }
    },
    "proof": {
      "k": "intro_exists",
      "w": {"k":"var","n":"y"},
      "sub": {
        "k": "split_and",
        "subs": [
          {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[1,"1"]]}}},
          {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"-1"],[1,"1"]]}}},
          {
            "k": "intro_exists",
            "w": {"k":"int","v":"0"},
            "sub": {"k":"true"}
          }
        ]
      }
    }
  }]
}"#;
    std::fs::write(&p, trace).unwrap();
    let out = Command::new(checker_bin()).arg(&p).output().unwrap();
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !out.status.success(),
        "variable-capture forgery in intro_exists must be rejected"
    );
}

#[test]
fn rejects_contradictory_exists_requires_under_source_binding() {
    let d = tmp_dir("exists_contra_req");
    let stub_tr = d.join("stub.json");
    std::fs::write(
        &stub_tr,
        r#"{"format":"flint-proof-trace-v1","source":"s.fl","vcs":[{"kind":"fn","item":"f","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[],"goal":{"k":"T"},"proof":{"k":"true"}}]}"#,
    )
    .unwrap();

    let cases: &[(&str, &str)] = &[
        (
            "empty_range_exists_req",
            "fn f() -> u64 requires exists k in 5..3: k == 4 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "unsat_body_exists_req",
            "fn f() -> u64 requires exists k in 0..5: k > 10 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "forall_vs_exists_req",
            "fn f(a: Slice<u64>, n: usize) -> u64 requires a.len == n requires forall k in 0..n: a[k] > 0 requires exists k in 0..n: a[k] == 0 ensures result == 0 { 0 } proof { omega }\n",
        ),
    ];

    for (tag, src) in cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                stub_tr.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("contradictory `requires`"),
            "checker failed to reject contradictory exists requires `{tag}`:\n{comb}"
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn rejects_contradictory_forall_select_requires_under_source_binding() {
    // Standalone checker regression: `flint-check-proof --source` MUST independently
    // reject contradictory `forall` + `Select` preconditions (exact, bounded, and shifted indices)
    // on forged traces, while never rejecting out-of-range controls!
    let d = tmp_dir("forall_select_contra_req");
    let stub_tr = d.join("stub.json");
    std::fs::write(
        &stub_tr,
        r#"{"format":"flint-proof-trace-v1","source":"s.fl","vcs":[{"kind":"fn","item":"f","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[],"goal":{"k":"T"},"proof":{"k":"true"}}]}"#,
    )
    .unwrap();

    let contra_cases: &[(&str, &str)] = &[
        (
            "forall_select_xs_len",
            "fn f(xs: Slice<u64>, i: usize) -> u64 requires forall k in 0..xs.len: xs[k] > 0 requires i < xs.len && xs[i] == 0 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "forall_select_bounded_j",
            "fn f(a: Slice<u64>, n: usize, j: usize) -> u64 requires n <= a.len requires forall k in 0..n: a[k] < 10 requires 0 <= j && j < n && a[j] >= 10 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "forall_select_shifted_j",
            "fn f(a: Slice<u64>, base: usize, n: usize, j: usize) -> u64 requires base + n <= a.len requires forall k in 0..n: a[base + k] == 1 requires base <= j && j < base + n && a[j] == 2 ensures result == 0 { 0 } proof { omega }\n",
        ),
        (
            "forall_select_shifted_base_plus_i",
            "fn f(a: Slice<u64>, base: usize, n: usize, i: usize) -> u64 requires base + n <= a.len requires forall k in 0..n: a[base + k] > 0 requires i < n && a[base + i] == 0 ensures result == 0 { 0 } proof { omega }\n",
        ),
    ];

    for (tag, src) in contra_cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                stub_tr.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("contradictory `requires`"),
            "checker failed to reject contradictory forall+select requires `{tag}`:\n{comb}"
        );
    }

    // Control: out-of-range `i >= n && a[i] == 0` MUST NOT be rejected as contradictory!
    let ctrl_sp = d.join("out_of_range_ctrl.fl");
    std::fs::write(
        &ctrl_sp,
        "fn f(a: Slice<u64>, n: usize, i: usize, x: u64) -> u64 requires n <= a.len && i < a.len requires forall k in 0..n: a[k] > 0 requires i >= n && a[i] == 0 && x * x == 2 ensures result == 0 { 0 } proof { omega }\n",
    )
    .unwrap();
    let ctrl_out = Command::new(checker_bin())
        .args([
            "--source",
            ctrl_sp.to_str().unwrap(),
            "--strict-termination",
            stub_tr.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let ctrl_comb = format!(
        "{}{}",
        String::from_utf8_lossy(&ctrl_out.stdout),
        String::from_utf8_lossy(&ctrl_out.stderr)
    );
    assert!(
        !ctrl_comb.contains("contradictory `requires`"),
        "checker falsely rejected out-of-range select requires as contradictory:\n{ctrl_comb}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_item8_forged_bitwise_rup_and_shift_attacks() {
    let d = tmp_dir("item8_attacks");

    // 1. Tampered RUP clause (trying to prove false `(x & y) == (x | y)` on u8 via forged empty RUP)
    let p_rup = d.join("forged_rup.json");
    let forged_rup = r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "bad_eq",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"255"}},
      {"k":"ge","a":{"k":"var","n":"y"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"y"},"b":{"k":"int","v":"255"}}
    ],
    "goal": {"k":"eq","a":{"k":"band","a":{"k":"var","n":"x"},"b":{"k":"var","n":"y"}},"b":{"k":"bor","a":{"k":"var","n":"x"},"b":{"k":"var","n":"y"}}},
    "proof": {
      "k": "refute",
      "tree": {
        "k": "bv_rup",
        "ax": [],
        "vb": [
          {"t":{"k":"var","n":"x"},"w":8,"lo":{"k":"farkas","terms":[[0,"1"],[4,"1"]]},"hi":{"k":"farkas","terms":[[1,"1"],[4,"1"]]}},
          {"t":{"k":"var","n":"y"},"w":8,"lo":{"k":"farkas","terms":[[2,"1"],[4,"1"]]},"hi":{"k":"farkas","terms":[[3,"1"],[4,"1"]]}}
        ],
        "sb": [],
        "nn": [],
        "fi": [0,1,2,3],
        "ni": [0],
        "rup": [[]]
      }
    }
  }]
}"#;
    std::fs::write(&p_rup, forged_rup).unwrap();
    let out = Command::new(checker_bin()).arg(&p_rup).output().unwrap();
    assert!(!out.status.success(), "forged empty RUP on SAT formula must be rejected");

    // 2. Non-RUP learned clause injected into `bv_rup`
    let p_bad_cl = d.join("bad_rup_clause.json");
    let bad_cl = forged_rup.replace("\"rup\": [[]]", "\"rup\": [[2],[-2],[]]");
    std::fs::write(&p_bad_cl, bad_cl).unwrap();
    let out2 = Command::new(checker_bin()).arg(&p_bad_cl).output().unwrap();
    assert!(!out2.status.success(), "non-RUP clause `[2]` must be rejected");

    // 3. Signed range attack: trying to apply `band_r` to `x: i32, y: i32` (`-2^31 <= x, y < 2^31`)
    let p_signed = d.join("signed_band_r.json");
    let signed_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "signed.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "bad_signed",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"-2147483648"}},
      {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"2147483647"}},
      {"k":"ge","a":{"k":"var","n":"y"},"b":{"k":"int","v":"-2147483648"}},
      {"k":"le","a":{"k":"var","n":"y"},"b":{"k":"int","v":"2147483647"}}
    ],
    "goal": {"k":"ge","a":{"k":"band","a":{"k":"var","n":"x"},"b":{"k":"var","n":"y"}},"b":{"k":"int","v":"0"}},
    "proof": {
      "k": "refute",
      "tree": {
        "k": "lia",
        "ax": [
          {"k":"band_r","a":{"k":"var","n":"x"},"b":{"k":"var","n":"y"},"p1":{"k":"farkas","terms":[[0,"1"],[5,"1"]]},"p2":{"k":"farkas","terms":[[2,"1"],[5,"1"]]}}
        ],
        "p": {"k":"farkas","terms":[[4,"1"],[5,"1"]]}
      }
    }
  }]
}"#;
    std::fs::write(&p_signed, signed_trace).unwrap();
    let out3 = Command::new(checker_bin()).arg(&p_signed).output().unwrap();
    assert!(!out3.status.success(), "signed band_r without valid non-negativity proof must be rejected");

    // 4. Out-of-range shift bound attack in source-bound mode:
    //    `theorem bad_shift(x: u32, s: u32) requires s <= 32 ensures (x >> s) <= x { omega }`
    //    Trace omits `contract_shift_safety` VC and proves only `goal` (mathematically `x / 2^s <= x` holds
    //    even for `s == 32`, so source-binding MUST require `contract_shift_safety` and reject!).
    let src_oob = d.join("oob_shift.fl");
    let tr_oob = d.join("oob_shift.json");
    std::fs::write(
        &src_oob,
        "theorem bad_shift(x: u32, s: u32) requires s <= 32 ensures (x >> s) <= x { omega }\n",
    )
    .unwrap();
    let oob_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "oob_shift.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "bad_shift",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"4294967295"}},
      {"k":"ge","a":{"k":"var","n":"s"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"s"},"b":{"k":"int","v":"4294967295"}},
      {"k":"le","a":{"k":"var","n":"s"},"b":{"k":"int","v":"32"}}
    ],
    "goal": {"k":"le","a":{"k":"shr","a":{"k":"var","n":"x"},"b":{"k":"var","n":"s"}},"b":{"k":"var","n":"x"}},
    "proof": {
      "k": "refute",
      "tree": {
        "k": "lia",
        "ax": [
          {"k":"shr_r","a":{"k":"var","n":"x"},"s":{"k":"var","n":"s"},"p1":{"k":"farkas","terms":[[0,"1"],[6,"1"]]},"p2":{"k":"farkas","terms":[[2,"1"],[6,"1"]]}}
        ],
        "p": {"k":"farkas","terms":[[5,"1"],[7,"1"]]}
      }
    }
  }]
}"#;
    std::fs::write(&tr_oob, oob_trace).unwrap();
    let out4 = Command::new(checker_bin())
        .args(["--source", src_oob.to_str().unwrap(), tr_oob.to_str().unwrap()])
        .output()
        .unwrap();
    let comb4 = format!(
        "{}{}",
        String::from_utf8_lossy(&out4.stdout),
        String::from_utf8_lossy(&out4.stderr)
    );
    assert!(
        !out4.status.success() && comb4.contains("contract_shift_safety"),
        "source-bound checker must reject trace missing contract_shift_safety for s <= 32:\n{comb4}"
    );

    // 5. Out-of-range leaf width `w = 64` in `bv_rup` MUST be rejected
    let p_wide = d.join("wide_bv.json");
    let wide_bv = forged_rup.replace("\"w\":8", "\"w\":64");
    std::fs::write(&p_wide, wide_bv).unwrap();
    let out5 = Command::new(checker_bin()).arg(&p_wide).output().unwrap();
    assert!(!out5.status.success(), "bv_rup leaf width > 32 must be rejected");

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_item9_for_break_continue_forged_traces() {
    let d = tmp_dir("item9_for_break_continue");

    let mk_forged = |item: &str| {
        format!(
            r#"{{
  "format": "flint-proof-trace-v1",
  "source": "{item}.fl",
  "vcs": [{{
    "kind": "fn",
    "item": "{item}",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {{}},
    "hyps": [],
    "goal": {{"k": "T"}},
    "proof": {{"k": "true"}}
  }}]
}}"#
        )
    };

    let cases: &[(&str, &str, &str)] = &[
        // 1. Forged trace claiming `i == a.len` after `while` with `break`
        (
            "broken_while_break",
            "fn broken_while_break(a: Slice<u64>, t: u64) -> usize ensures result == a.len {\n  let mut i: usize = 0\n  while i < a.len invariant i <= a.len decreases a.len - i {\n    if a[i] == t { break }\n    i = i + 1\n  }\n  i\n} proof { omega }\n",
            "missing or mismatched proof obligation",
        ),
        // 2. Forged trace for non-decreasing `continue` in `while`
        (
            "non_dec_continue",
            "fn non_dec_continue(a: Slice<u64>) -> usize ensures result == a.len {\n  let mut i: usize = 0\n  while i < a.len invariant i <= a.len decreases a.len - i {\n    if a[i] == 0 { continue }\n    i = i + 1\n  }\n  i\n} proof { omega }\n",
            "missing or mismatched proof obligation",
        ),
        // 3. Forged trace for broken `for` invariant on `continue`
        (
            "broken_for_cont",
            "fn broken_for_cont(a: Slice<u8>) -> usize requires a.len <= 100 ensures result <= a.len {\n  let mut c: usize = 0\n  for i in 0..a.len invariant c <= i {\n    if a[i] == 0 { c = c + 2\n continue }\n    c = c + 1\n  }\n  c\n} proof { omega }\n",
            "missing or mismatched proof obligation",
        ),
        // 4. Forged trace for `for i in lo..hi` claiming `hi >= lo`
        (
            "broken_for_empty",
            "fn broken_for_empty(lo: usize, hi: usize) -> usize ensures hi >= lo {\n  for i in lo..hi invariant lo <= i && i <= hi {}\n  0\n} proof { omega }\n",
            "missing or mismatched proof obligation",
        ),
        // 5. Raw source attempting to mutate `for` loop variable `i` directly inside body
        (
            "mutate_for_var",
            "fn mutate_for_var(n: usize) -> usize ensures result == 0 {\n  for i in 0..n { i = i + 1 }\n  0\n} proof { omega }\n",
            "cannot mutate `for` loop variable",
        ),
        // 6. `break` outside any loop
        (
            "break_outside_loop",
            "fn break_outside_loop() -> usize ensures result == 0 {\n  break\n  0\n} proof { omega }\n",
            "`break` outside of any loop",
        ),
        // 7. Unknown loop label in `continue 'missing`
        (
            "unknown_label_cont",
            "fn unknown_label_cont(n: usize) -> usize ensures result == 0 {\n  for i in 0..n { continue 'missing }\n  0\n} proof { omega }\n",
            "unknown loop label `'missing`",
        ),
        // 8. Labeled `continue 'outer` skipping outer `decreases`
        (
            "labeled_cont_outer_inf",
            "fn labeled_cont_outer_inf(n: usize, m: usize) -> usize ensures result == n {\n  let mut i: usize = 0\n  'outer: while i < n invariant i <= n decreases n - i {\n    for j in 0..m invariant i < n { if j == 0 { continue 'outer } }\n    i = i + 1\n  }\n  i\n} proof { omega }\n",
            "missing or mismatched proof obligation",
        ),
    ];

    for (name, src, expected) in cases {
        let fl = d.join(format!("{name}.fl"));
        let tr = d.join(format!("{name}.json"));
        std::fs::write(&fl, src).unwrap();
        std::fs::write(&tr, mk_forged(name)).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                fl.to_str().unwrap(),
                "--strict-termination",
                tr.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains(expected),
            "checker failed to reject `{name}` with `{expected}`:\n{comb}"
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_item10_forged_struct_inout_and_linear_buf_traces() {
    let d = tmp_dir("item10_forged");

    // 1. Forged trace omitting overflow check on `p.a = p.a + 1` for `u8` field
    let src_ov = d.join("ov.fl");
    let tr_ov = d.join("ov.json");
    std::fs::write(
        &src_ov,
        "struct SmallPair { a: u8, b: u8 }\nfn bump_u8(inout p: SmallPair) ensures p.a == old(p.a) + 1 && p.b == old(p.b) { p.a = p.a + 1 } proof { omega }\n",
    )
    .unwrap();
    // Forged trace proves `p__f_a + 1 == p__f_a + 1 && p__f_b == p__f_b` WITHOUT the `p__f_a + 1 <= 255` safety obligation!
    let forged_ov = r#"{
  "format": "flint-proof-trace-v1",
  "source": "ov.fl",
  "vcs": [{
    "kind": "fn",
    "item": "bump_u8",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"p__f_a"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"p__f_a"},"b":{"k":"int","v":"255"}},
      {"k":"ge","a":{"k":"var","n":"__old_p__f_a"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"__old_p__f_a"},"b":{"k":"int","v":"255"}},
      {"k":"ge","a":{"k":"var","n":"p__f_b"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"p__f_b"},"b":{"k":"int","v":"255"}},
      {"k":"ge","a":{"k":"var","n":"__old_p__f_b"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"__old_p__f_b"},"b":{"k":"int","v":"255"}}
    ],
    "goal": {"k":"and","fs":[
      {"k":"eq","a":{"k":"add","a":{"k":"var","n":"p__f_a"},"b":{"k":"int","v":"1"}},"b":{"k":"add","a":{"k":"var","n":"p__f_a"},"b":{"k":"int","v":"1"}}},
      {"k":"eq","a":{"k":"var","n":"p__f_b"},"b":{"k":"var","n":"p__f_b"}}
    ]},
    "proof": {"k":"true"}
  }]
}"#;
    std::fs::write(&tr_ov, forged_ov).unwrap();
    let out1 = Command::new(checker_bin())
        .args(["--source", src_ov.to_str().unwrap(), "--strict-termination", tr_ov.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !out1.status.success(),
        "forged trace dropping u8 overflow check on struct field mutation MUST be rejected"
    );

    // 2. Forged trace dropping loop havoc on modified struct field `p.b`
    let src_loop = d.join("loop_b.fl");
    let tr_loop = d.join("loop_b.json");
    std::fs::write(
        &src_loop,
        "struct Pair { a: u64, b: u64 }\nfn bad_loop(inout p: Pair, n: u64) requires n <= 10 && p.b <= 100 ensures p.b == old(p.b) { let mut i: u64 = 0; while i < n invariant i <= n && p.b <= 110 decreases n - i { p.b = p.b + 1; i = i + 1 } } proof { omega }\n",
    )
    .unwrap();
    let forged_loop = r#"{
  "format": "flint-proof-trace-v1",
  "source": "loop_b.fl",
  "vcs": [{
    "kind": "fn",
    "item": "bad_loop",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k":"eq","a":{"k":"var","n":"p__f_b"},"b":{"k":"var","n":"p__f_b"}},
    "proof": {"k":"true"}
  }]
}"#;
    std::fs::write(&tr_loop, forged_loop).unwrap();
    let out2 = Command::new(checker_bin())
        .args(["--source", src_loop.to_str().unwrap(), "--strict-termination", tr_loop.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !out2.status.success(),
        "forged trace dropping loop havoc on modified struct field `p.b` MUST be rejected"
    );

    // 3. Forged trace dropping OOB check on linear struct `Buf` write `s.buf[idx] = val`
    let src_oob = d.join("lin_oob.fl");
    let tr_oob = d.join("lin_oob.json");
    std::fs::write(
        &src_oob,
        "linear struct State { buf: Buf<u64>, tag: u64 }\nfn bad_set(inout s: State, idx: usize, val: u64) ensures s.tag == old(s.tag) { s.buf[idx] = val } proof { omega }\n",
    )
    .unwrap();
    let forged_oob = r#"{
  "format": "flint-proof-trace-v1",
  "source": "lin_oob.fl",
  "vcs": [{
    "kind": "fn",
    "item": "bad_set",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {"__old_s__f_buf":["0","18446744073709551615"],"s__f_buf":["0","18446744073709551615"]},
    "hyps": [],
    "goal": {"k":"eq","a":{"k":"var","n":"s__f_tag"},"b":{"k":"var","n":"s__f_tag"}},
    "proof": {"k":"true"}
  }]
}"#;
    std::fs::write(&tr_oob, forged_oob).unwrap();
    let out3 = Command::new(checker_bin())
        .args(["--source", src_oob.to_str().unwrap(), "--strict-termination", tr_oob.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !out3.status.success(),
        "forged trace omitting bounds check on linear struct `s.buf[idx] = val` MUST be rejected"
    );

    // 4. Forged trace dropping `s.buf` havoc across `mutate_buf(inout s)` call
    let src_hav = d.join("lin_havoc.fl");
    let tr_hav = d.join("lin_havoc.json");
    std::fs::write(
        &src_hav,
        "linear struct State { buf: Buf<u64>, tag: u64 }\nfn mutate_buf(inout s: State) requires s.buf.len > 0 ensures s.buf.len == old(s.buf.len) && s.buf[0] == 99 { s.buf[0] = 99 } proof { omega }\nfn bad_call(inout s: State) requires s.buf.len > 0 ensures s.buf[0] == old(s.buf[0]) { mutate_buf(inout s) } proof { omega }\n",
    )
    .unwrap();
    let forged_hav = r#"{
  "format": "flint-proof-trace-v1",
  "source": "lin_havoc.fl",
  "vcs": [{
    "kind": "fn",
    "item": "bad_call",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {"__old_s__f_buf":["0","18446744073709551615"],"s__f_buf":["0","18446744073709551615"]},
    "hyps": [],
    "goal": {"k":"eq","a":{"k":"sel","arr":"s__f_buf","i":{"k":"int","v":"0"}},"b":{"k":"sel","arr":"s__f_buf","i":{"k":"int","v":"0"}}},
    "proof": {"k":"true"}
  }]
}"#;
    std::fs::write(&tr_hav, forged_hav).unwrap();
    let out4 = Command::new(checker_bin())
        .args(["--source", src_hav.to_str().unwrap(), "--strict-termination", tr_hav.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !out4.status.success(),
        "forged trace dropping `s.buf` havoc across `mutate_buf(inout s)` MUST be rejected"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn rejects_item11_enum_match_forged_traces() {
    let d = tmp_dir("item11_enum");

    // 1. Forged trace confusing enum tag (`Some(x)` vs `None`) under `--source`
    let src1 = d.join("tag_confuse.fl");
    let tr1 = d.join("tag_confuse.json");
    std::fs::write(
        &src1,
        "fn f(x: u64) -> Option<u64> ensures result == None { Some(x) } proof { omega }\n",
    )
    .unwrap();
    // Forged proof pretends goal is `1 == 1` instead of `1 == 0`
    let forged1 = r#"{
  "format": "flint-proof-trace-v1",
  "source": "tag_confuse.fl",
  "vcs": [{
    "kind": "fn",
    "item": "f",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}
    ],
    "goal": {"k":"eq","a":{"k":"int","v":"1"},"b":{"k":"int","v":"1"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"]]}}}
  }]
}"#;
    std::fs::write(&tr1, forged1).unwrap();
    let o1 = Command::new(checker_bin())
        .args(["--source", src1.to_str().unwrap(), tr1.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!o1.status.success(), "forged tag confusion trace must be rejected");

    // 2. Forged trace confusing payload (`Some(x)` vs `Some(x + 1)`) under `--source`
    let src2 = d.join("payload_confuse.fl");
    let tr2 = d.join("payload_confuse.json");
    std::fs::write(
        &src2,
        "fn g(x: u64) -> Option<u64> requires x < 100 ensures result == Some(x + 1) { Some(x) } proof { omega }\n",
    )
    .unwrap();
    // Forged trace drops payload equality check and only proves tag `1 == 1`
    let forged2 = r#"{
  "format": "flint-proof-trace-v1",
  "source": "payload_confuse.fl",
  "vcs": [{
    "kind": "fn",
    "item": "g",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},
      {"k":"lt","a":{"k":"var","n":"x"},"b":{"k":"int","v":"100"}}
    ],
    "goal": {"k":"eq","a":{"k":"int","v":"1"},"b":{"k":"int","v":"1"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[3,"1"]]}}}
  }]
}"#;
    std::fs::write(&tr2, forged2).unwrap();
    let o2 = Command::new(checker_bin())
        .args(["--source", src2.to_str().unwrap(), tr2.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!o2.status.success(), "forged payload confusion trace must be rejected");

    // 3. Forged trace exploiting guard fallthrough bug (omitting `!(v > 10)` vs claiming `v <= 5`)
    let src3 = d.join("guard_bug.fl");
    let tr3 = d.join("guard_bug.json");
    std::fs::write(
        &src3,
        "fn h(opt: Option<u64>) -> u64 ensures result <= 5 { match opt { Some(v) if v > 10 => 0, Some(v) => v, None => 0 } } proof { omega }\n",
    )
    .unwrap();
    // Forged trace replaces second arm's `v <= 5` with `0 <= 5`
    let forged3 = r#"{
  "format": "flint-proof-trace-v1",
  "source": "guard_bug.fl",
  "vcs": [{
    "kind": "fn",
    "item": "h",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"opt__tag"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"opt__tag"},"b":{"k":"int","v":"1"}}
    ],
    "goal": {"k":"le","a":{"k":"int","v":"0"},"b":{"k":"int","v":"5"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"]]}}}
  }]
}"#;
    std::fs::write(&tr3, forged3).unwrap();
    let o3 = Command::new(checker_bin())
        .args(["--source", src3.to_str().unwrap(), tr3.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!o3.status.success(), "forged guard fallthrough trace must be rejected");

    // 4. Forged trace omitting arm overflow check (`Op::Add(a, b) => a + b` without bounds)
    let src4 = d.join("arm_ovf.fl");
    let tr4 = d.join("arm_ovf.json");
    std::fs::write(
        &src4,
        "enum Op { Zero, Add(u64, u64) }\nfn eval(op: Op) -> u64 ensures result >= 0 { match op { Op::Zero => 0, Op::Add(a, b) => a + b } } proof { omega }\n",
    )
    .unwrap();
    let forged4 = r#"{
  "format": "flint-proof-trace-v1",
  "source": "arm_ovf.fl",
  "vcs": [{
    "kind": "fn",
    "item": "eval",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"op__tag"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"op__tag"},"b":{"k":"int","v":"1"}}
    ],
    "goal": {"k":"ge","a":{"k":"int","v":"0"},"b":{"k":"int","v":"0"}},
    "proof": {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"]]}}}
  }]
}"#;
    std::fs::write(&tr4, forged4).unwrap();
    let o4 = Command::new(checker_bin())
        .args(["--source", src4.to_str().unwrap(), tr4.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!o4.status.success(), "forged arm overflow trace must be rejected");

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_forged_item12_recursive_fn_attacks_without_compiler() {
    // Directly invoke `flint-check-proof --source` on forged valid-looking traces (NO compiler!)
    // for every unsound recursive-function attack:
    //   1. Missing `decreases` on direct recursion -> rejected with "recursive call cycle"
    //   2. Unproven member in mutual cycle (even when verified member has `decreases`) -> rejected with "recursive call cycle"
    //   3. `sorry` member in recursive cycle (even with `decreases`) -> rejected with "recursive call cycle"
    //   4. Indirect fn-ptr cycle (even when all members have `decreases` + `proof`) -> rejected with "recursive call cycle"
    //   5. Non-decreasing self call `f(n) -> f(n)` with forged trace omitting decrease check -> rejected
    //   6. Non-decreasing mutual cycle `a(n) -> b(n)` + `b(n) -> a(n - 1)` with forged trace -> rejected
    //   7. Negative `decreases` (`decreases -n` on `i64`) with forged trace omitting `decreases_entry` -> rejected
    //   8. Parameter mutation trick (`inout n`, `n = n + 1; m = n - 1; bad(inout m)`) with forged trace -> rejected
    let d = tmp_dir("item12_forged");

    let forged_ok_trace = |item: &str| {
        format!(
            r#"{{
  "format": "flint-proof-trace-v1",
  "source": "rec.fl",
  "vcs": [
    {{
      "kind": "fn",
      "item": "{item}",
      "obligation": "decreases_entry",
      "arr_bounds": {{}},
      "hyps": [],
      "goal": {{"k": "T"}},
      "proof": {{"k": "true"}}
    }},
    {{
      "kind": "fn",
      "item": "{item}",
      "obligation": "entry_and_postcondition",
      "arr_bounds": {{}},
      "hyps": [],
      "goal": {{"k": "T"}},
      "proof": {{"k": "true"}}
    }}
  ]
}}"#
        )
    };

    // Callgraph-level cycle rejections (MUST fail even with `--allow-unbound-fn`!)
    let cg_cases: &[(&str, &str)] = &[
        (
            "missing_decreases",
            "fn bad(n: u64) -> u64 ensures result == 0 { if n == 0 { return 0 }\n bad(n - 1) } proof { omega }\n",
        ),
        (
            "unproven_member_in_cycle",
            "fn hop(n: u64) -> u64 { if n == 0 { return 0 }\n bad(n - 1) }\nfn bad(n: u64) -> u64 ensures result == 0 decreases n { if n == 0 { return 0 }\n hop(n) } proof { omega }\n",
        ),
        (
            "sorry_in_cycle",
            "fn bad(n: u64) -> u64 ensures result == 0 decreases n { if n == 0 { return 0 }\n bad(n - 1) } proof { sorry }\n",
        ),
        (
            "fnptr_in_cycle_with_decreases",
            "fn via(n: u64) -> u64 ensures result == 0 decreases n { if n == 0 { return 0 }\n bad(n - 1) } proof { omega }\nfn bad(n: u64) -> u64 ensures result == 0 decreases n { if n == 0 { return 0 }\n let g = via\n g(n) } proof { omega }\n",
        ),
        (
            "header_rec_call",
            "fn bad(n: u64) -> u64 requires bad(n) == 0 ensures result == 0 decreases n { 0 } proof { omega }\n",
        ),
    ];

    for (tag, src) in cg_cases {
        let sp = d.join(format!("{tag}.fl"));
        let tp = d.join(format!("{tag}.json"));
        std::fs::write(&sp, src).unwrap();
        std::fs::write(&tp, forged_ok_trace("bad")).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--allow-unbound-fn",
                tp.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("recursive call cycle"),
            "[{tag}] checker failed to reject cycle even with --allow-unbound-fn:\n{comb}"
        );
    }

    // Source-bound VC-level rejections (forged trace with trivial `T` goal MUST be rejected because
    // the checker independently regenerates `decreases_entry` and `D_callee < old(D_caller)` VCs!)
    let vc_cases: &[(&str, &str, &str)] = &[
        (
            "non_decreasing_self",
            "fn bad(n: u64) -> u64 ensures result == 0 decreases n { bad(n) } proof { omega }\n",
            "bad",
        ),
        (
            "negative_decreases_i64",
            "fn bad(n: i64) -> i64 requires n >= 1 && n <= 100 ensures result == 0 decreases -n { if n <= 1 { return 0 }\n bad(n - 1) } proof { omega }\n",
            "bad",
        ),
        (
            "param_mutation_inout",
            "fn bad(inout n: u64) -> u64 requires n <= 100 ensures result == 0 decreases n { n = n + 1\n if n == 0 { return 0 }\n let mut m: u64 = n - 1\n bad(inout m) } proof { omega }\n",
            "bad",
        ),
    ];

    for (tag, src, item) in vc_cases {
        let sp = d.join(format!("{tag}.fl"));
        let tp = d.join(format!("{tag}.json"));
        std::fs::write(&sp, src).unwrap();
        std::fs::write(&tp, forged_ok_trace(item)).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                tp.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("source-binding FAIL"),
            "[{tag}] checker failed to reject forged trace:\n{comb}"
        );
    }

    // Mutual non-decreasing cycle with forged traces for BOTH `a` and `b`
    let m_src = "fn a(n: u64) -> u64 ensures result == 0 decreases n { if n == 0 { return 0 }\n b(n) } proof { omega }\nfn b(n: u64) -> u64 ensures result == 0 decreases n { if n == 0 { return 0 }\n a(n - 1) } proof { omega }\n";
    let m_tr = r#"{
  "format": "flint-proof-trace-v1",
  "source": "m.fl",
  "vcs": [
    {"kind":"fn","item":"a","obligation":"decreases_entry","arr_bounds":{},"hyps":[],"goal":{"k":"T"},"proof":{"k":"true"}},
    {"kind":"fn","item":"a","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[],"goal":{"k":"T"},"proof":{"k":"true"}},
    {"kind":"fn","item":"b","obligation":"decreases_entry","arr_bounds":{},"hyps":[],"goal":{"k":"T"},"proof":{"k":"true"}},
    {"kind":"fn","item":"b","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[],"goal":{"k":"T"},"proof":{"k":"true"}}
  ]
}"#;
    let m_sp = d.join("mutual_nondec.fl");
    let m_tp = d.join("mutual_nondec.json");
    std::fs::write(&m_sp, m_src).unwrap();
    std::fs::write(&m_tp, m_tr).unwrap();
    let m_out = Command::new(checker_bin())
        .args([
            "--source",
            m_sp.to_str().unwrap(),
            "--strict-termination",
            m_tp.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let m_comb = format!(
        "{}{}",
        String::from_utf8_lossy(&m_out.stdout),
        String::from_utf8_lossy(&m_out.stderr)
    );
    assert!(
        !m_out.status.success() && m_comb.contains("source-binding FAIL"),
        "mutual_nondec forged trace MUST be rejected:\n{m_comb}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item13_generic_standalone_checker_rejects_forged_traces_and_bad_types() {
    let d = tmp_dir("item13_generic");

    let run_chk = |src_name: &str, src: &str, trace: &str| -> (bool, String) {
        let sp = d.join(format!("{src_name}.fl"));
        let tp = d.join(format!("{src_name}.json"));
        std::fs::write(&sp, src).unwrap();
        std::fs::write(&tp, trace).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                tp.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        (out.status.success(), comb)
    };

    // 1. Generic fn instantiated at `f64` MUST be rejected directly by `flint-check-proof --source`
    //    even if handed a forged trace.
    let f64_src = r#"
fn id<T>(x: T) -> T
  ensures result == x
{ x } proof { omega }

fn main() {
  let _ = id(3.14)
}
"#;
    let f64_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad_f64.fl",
  "vcs": [{
    "kind": "fn",
    "item": "id$g$f64$e",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    let (ok, msg) = run_chk("bad_f64", f64_src, f64_trace);
    assert!(
        !ok && msg.contains("source-binding FAIL") && msg.contains("f64"),
        "expected f64 generic instantiation rejection:\n{msg}"
    );

    // 2. Generic `inc<T>` with `requires x < 1000` instantiated at `u8` (overflows u8 at x=255):
    //    a forged trace with trivial `True` goal MUST be rejected!
    let u8_ovf_src = r#"
fn inc<T>(x: T) -> T
  requires x < 1000
  ensures result == x + 1
{ x + 1 } proof { omega }

fn use_u8(a: u8) -> u8 { inc(a) }
"#;
    let u8_ovf_forged = r#"{
  "format": "flint-proof-trace-v1",
  "source": "u8_ovf.fl",
  "vcs": [{
    "kind": "fn",
    "item": "inc$g$u8$e",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"255"}},
      {"k":"lt","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1000"}}
    ],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;
    let (ok, msg) = run_chk("u8_ovf", u8_ovf_src, u8_ovf_forged);
    assert!(
        !ok && msg.contains("source-binding FAIL"),
        "expected u8 overflow forged trace rejection:\n{msg}"
    );

    // 3. Source calls `foo<u64>` AND `foo<u8>`, forged trace omits `foo$g$u8$e` -> MUST reject!
    let two_inst_src = r#"
fn id<T>(x: T) -> T
  ensures result == x
{ x } proof { omega }

fn call_both(a: u64, b: u8) -> u64 {
  let x = id(a)
  let y = id(b)
  x + (y as u64)
}
"#;
    let dropped_u8_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "drop_u8.fl",
  "vcs": [{
    "kind": "fn",
    "item": "id$g$u64$e",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [
      {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
      {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}
    ],
    "goal": {"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"var","n":"x"}},
    "proof": {"k":"true"}
  }]
}"#;
    let (ok, msg) = run_chk("drop_u8", two_inst_src, dropped_u8_trace);
    assert!(
        !ok && msg.contains("source-binding FAIL") && msg.contains("id$g$u8$e"),
        "expected missing id$g$u8$e rejection:\n{msg}"
    );

    // 4. Forged trace claims `id$g$u8$e` has `u64` domain bounds (`0..=18446744073709551615`) -> MUST reject!
    let wrong_bounds_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "wrong_bounds.fl",
  "vcs": [
    {
      "kind": "fn",
      "item": "id$g$u64$e",
      "obligation": "entry_and_postcondition",
      "arr_bounds": {},
      "hyps": [
        {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
        {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}
      ],
      "goal": {"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"var","n":"x"}},
      "proof": {"k":"true"}
    },
    {
      "kind": "fn",
      "item": "id$g$u8$e",
      "obligation": "entry_and_postcondition",
      "arr_bounds": {},
      "hyps": [
        {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
        {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}
      ],
      "goal": {"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"var","n":"x"}},
      "proof": {"k":"true"}
    }
  ]
}"#;
    let (ok, msg) = run_chk("wrong_bounds", two_inst_src, wrong_bounds_trace);
    assert!(
        !ok && msg.contains("source-binding FAIL") && msg.contains("id$g$u8$e"),
        "expected wrong domain bounds on id$g$u8$e rejection:\n{msg}"
    );

    // 5. Forged trace supplying unmangled `id` instead of concrete `id$g$u64$e` + `id$g$u8$e` -> MUST reject!
    let unmangled_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "unmangled.fl",
  "vcs": [{
    "kind": "fn",
    "item": "id",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"var","n":"x"}},
    "proof": {"k":"true"}
  }]
}"#;
    let (ok, msg) = run_chk("unmangled", two_inst_src, unmangled_trace);
    assert!(
        !ok && msg.contains("source-binding FAIL"),
        "expected rejection when trace substitutes unmangled template for concrete instantiations:\n{msg}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn directly_rejects_forged_item14_alloc_and_i128_traces_without_compiler() {
    // Standalone checker regression (zero compiler involvement):
    // Verifies that `flint-check-proof --source --strict-termination` independently rejects
    // forged traces for:
    //  - `Alloc` / `Buf::push` false length, false pushed value, loop havoc violation,
    //    disallowed `with { Fs }` effect, use-after-`free()`,
    //  - `u128` / `i128` false upper bounds (`u64::MAX`, `i128::MAX`), unbounded `u128` addition
    //    overflow, unbounded `i128` negation overflow, and unbounded `u128 as u64` narrowing cast.
    let d = tmp_dir("item14_alloc_i128");

    let forged_fn = |item: &str| {
        format!(
            r#"{{"format":"flint-proof-trace-v1","source":"bad.fl","vcs":[{{"kind":"fn","item":"{item}","obligation":"entry_and_postcondition","arr_bounds":{{}},"hyps":[],"goal":{{"k":"T"}},"proof":{{"k":"true"}}}}]}}"#
        )
    };
    let forged_thm = |item: &str| {
        format!(
            r#"{{"format":"flint-proof-trace-v1","source":"bad.fl","vcs":[{{"kind":"theorem","item":"{item}","obligation":"goal","arr_bounds":{{}},"hyps":[],"goal":{{"k":"T"}},"proof":{{"k":"true"}}}}]}}"#
        )
    };

    let fn_cases: &[(&str, &str, &str)] = &[
        (
            "push_false_len",
            "fn bad(inout b: Buf<u64>, x: u64) with { Alloc } requires b.len < 1000 ensures b.len == old(b.len) { b.push(x) } proof { omega }\n",
            "bad",
        ),
        (
            "push_false_val",
            "fn bad(inout b: Buf<u64>, x: u64) with { Alloc } requires b.len < 1000 && x < 1000 ensures b[old(b.len)] == x + 1 { b.push(x) } proof { omega }\n",
            "bad",
        ),
        (
            "push_loop_havoc_len",
            "fn bad(inout b: Buf<u64>, n: usize) with { Alloc } requires b.len < 1000 && n <= 10 ensures b.len == old(b.len) {\n  let mut i: usize = 0\n  while i < n invariant i <= n invariant b.len <= 1000 + i decreases n - i {\n    b.push(i as u64)\n    i = i + 1\n  }\n} proof { omega }\n",
            "bad",
        ),
        (
            "disallowed_fs_effect",
            "fn bad(x: u64) -> u64 with { Fs } ensures result == x { x } proof { omega }\n",
            "bad",
        ),
        (
            "use_after_free",
            "fn bad() -> usize with { Alloc } ensures result == 0 {\n  let mut b: Buf<u64> = Buf<u64>::new()\n  b.free()\n  b.len\n} proof { omega }\n",
            "bad",
        ),
        (
            "u128_add_overflow",
            "fn bad(a: u128, b: u128) -> u128 ensures result == a + b { a + b } proof { omega }\n",
            "bad",
        ),
        (
            "i128_neg_overflow",
            "fn bad(x: i128) -> i128 ensures result == 0 - x { 0 - x } proof { omega }\n",
            "bad",
        ),
        (
            "u128_narrow_cast_overflow",
            "fn bad(x: u128) -> u64 ensures result == x { x as u64 } proof { omega }\n",
            "bad",
        ),
    ];

    for (tag, src, item) in fn_cases {
        let sp = d.join(format!("{tag}.fl"));
        let tp = d.join(format!("{tag}.json"));
        std::fs::write(&sp, src).unwrap();
        std::fs::write(&tp, forged_fn(item)).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                tp.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "[{tag}] checker UNSOUNDLY accepted forged trace:\n{comb}"
        );
    }

    let thm_cases: &[(&str, &str, &str)] = &[
        (
            "u128_le_u64_max",
            "theorem t(x: u128) ensures x <= 18446744073709551615 { omega }\n",
            "t",
        ),
        (
            "u128_le_i128_max",
            "theorem t(x: u128) ensures x <= 170141183460469231731687303715884105727 { omega }\n",
            "t",
        ),
    ];
    for (tag, src, item) in thm_cases {
        let sp = d.join(format!("{tag}.fl"));
        let tp = d.join(format!("{tag}.json"));
        std::fs::write(&sp, src).unwrap();
        std::fs::write(&tp, forged_thm(item)).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                tp.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "[{tag}] checker UNSOUNDLY accepted forged theorem trace:\n{comb}"
        );
    }

    // Also test a forged Farkas trace attempting to prove `x <= 170141183460469231731687303715884105727`
    // under exact `u128` domain `[0, 340282366920938463463374607431768211455]`.
    let u128_src = d.join("u128_farkas.fl");
    let u128_tr = d.join("u128_farkas.json");
    std::fs::write(
        &u128_src,
        "theorem t(x: u128) ensures x <= 170141183460469231731687303715884105727 { omega }\n",
    )
    .unwrap();
    std::fs::write(
        &u128_tr,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "u128_farkas.fl",
  "vcs": [{
    "kind": "theorem",
    "item": "t",
    "obligation": "goal",
    "arr_bounds": {},
    "hyps": [
      {"k": ">=", "a": {"k": "v", "n": "x"}, "b": {"k": "i", "v": "0"}},
      {"k": "<=", "a": {"k": "v", "n": "x"}, "b": {"k": "i", "v": "340282366920938463463374607431768211455"}}
    ],
    "goal": {"k": "<=", "a": {"k": "v", "n": "x"}, "b": {"k": "i", "v": "170141183460469231731687303715884105727"}},
    "proof": {
      "k": "refute",
      "theory_axioms": [],
      "refutation": {"k": "farkas", "terms": [{"i": 1, "c": "1"}, {"i": 2, "c": "1"}]}
    }
  }]
}"#,
    )
    .unwrap();
    let f_out = Command::new(checker_bin())
        .args([
            "--source",
            u128_src.to_str().unwrap(),
            "--strict-termination",
            u128_tr.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !f_out.status.success(),
        "forged Farkas proof for u128 <= i128::MAX MUST be rejected"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn audit_eb67f76_generic_routes_unproven_transitivity_and_12x11_matrix_rejected() {
    let d = tmp_dir("audit_eb67f76");

    // Real valid traces with `source_sha256` stripped so every check exercises source-binding
    // generic instantiation discovery & VC generation directly.
    let get_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"get.fl","vcs":[{"kind":"fn","item":"get$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{"a":["0","18446744073709551615"]},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"len","a":"a"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"len","a":"a"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"and","fs":[{"k":"lt","a":{"k":"var","n":"x"},"b":{"k":"int","v":"256"}},{"k":"ge","a":{"k":"len","a":"a"},"b":{"k":"int","v":"1"}}]}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"18446744073709551615"}},{"k":"imp","a":{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}},"b":{"k":"and","fs":[{"k":"ge","a":{"k":"int","v":"0"},"b":{"k":"int","v":"0"}},{"k":"lt","a":{"k":"int","v":"0"},"b":{"k":"len","a":"a"}},{"k":"eq","a":{"k":"sel","a":"a","i":{"k":"int","v":"0"}},"b":{"k":"sel","a":"a","i":{"k":"int","v":"0"}}}]}},{"k":"imp","a":{"k":"lt","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}},"b":{"k":"and","fs":[{"k":"ge","a":{"k":"int","v":"1000000000000"},"b":{"k":"int","v":"0"}},{"k":"lt","a":{"k":"int","v":"1000000000000"},"b":{"k":"len","a":"a"}},{"k":"eq","a":{"k":"sel","a":"a","i":{"k":"int","v":"1000000000000"}},"b":{"k":"sel","a":"a","i":{"k":"int","v":"0"}}}]}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[{"k":"len_nn","a":"a"}],"p":{"k":"farkas","terms":[[0,"1"],[6,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[{"k":"len_nn","a":"a"}],"p":{"k":"farkas","terms":[[4,"1"],[6,"1"]]}}},{"k":"intro_imp","sub":{"k":"refute","tree":{"k":"lia","ax":[{"k":"len_nn","a":"a"}],"p":{"k":"farkas","terms":[[5,"1"],[7,"1"]]}}}},{"k":"intro_imp","sub":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[{"k":"len_nn","a":"a"}],"p":{"k":"farkas","terms":[[0,"1"],[6,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[{"k":"len_nn","a":"a"},{"k":"arr_b","a":"a","i":{"k":"int","v":"0"}},{"k":"arr_b","a":"a","i":{"k":"int","v":"1000000000000"}}],"p":{"k":"farkas","terms":[[0,"1"],[6,"1"]]}}}]}}]}}]}"#;

    let probe_u8_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"255"}}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}]}}]}"#;
    let probe_u16_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"65535"}}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}]}}]}"#;
    let probe_u32_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"4294967295"}}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}]}}]}"#;
    let probe_signed_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"10"}}],"goal":{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},"proof":{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}}]}"#;
    let probe_wide128_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}],"goal":{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},"proof":{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[1,"1"],[2,"1"]]}}}}]}"#;
    let probe_u64_u128_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u128$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"340282366920938463463374607431768211455"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"340282366920938463463374607431768211455"}},{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}]}}]}"#;

    let run_reject = |tag: &str, src: &str, trace: &str| {
        let sp = d.join(format!("{tag}.fl"));
        let tp = d.join(format!("{tag}.json"));
        std::fs::write(&sp, src).unwrap();
        std::fs::write(&tp, trace).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                tp.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "[{tag}] standalone checker UNSOUNDLY accepted forged trace:\n{comb}"
        );
    };

    // Audit 1 exact segfault repro (`bytes.pop()` -> `get<T>`).
    run_reject(
        "audit1_exact_get_pop",
        r#"
fn get<T>(x: T, a: Slice<u64>) -> u64
  requires x < 256 && a.len >= 1
  ensures result == a[0]
{
  let y = x + 1
  let i: usize = if y >= 1 { 0 } else { 1000000000000 }
  a[i]
} proof { omega }
fn main() with { Alloc, Fs } {
  let mut bytes = Buf<u8>::new()
  bytes.push(255 as u8)
  let mut b = Buf<u64>::new()
  b.push(7)
  let last = bytes.pop()
  Fs.print_u64(get(last, b.as_slice()))
  b.free()
  bytes.free()
}
"#,
        get_u64_trace,
    );

    // Audit 2: transitive call through unproven generic fn AND generic methods.
    run_reject(
        "audit2_unproven_generic_fn_h",
        r#"
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn h<T>(a: T) -> T { probe(a) }
fn k(a: u8) -> u8 { h(a) }
"#,
        probe_u8_u64_trace,
    );
    run_reject(
        "audit2_unproven_generic_impl_method",
        r#"
struct W<T> { v: T }
impl<T> W<T> { fn h(self) -> T { probe(self.v) } }
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn k(a: u8) -> u8 { let w = W { v: a }; w.h() }
"#,
        probe_u8_u64_trace,
    );
    run_reject(
        "audit2_unproven_generic_method_on_concrete_struct",
        r#"
struct K { tag: u64 }
impl K { fn h<T>(self, a: T) -> T { probe(a) } }
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn k(a: u8) -> u8 { let c = K { tag: 0 }; c.h(a) }
"#,
        probe_u8_u64_trace,
    );
    // Audit 1: f64 NaN route bypassing f64 ban.
    let probe_eq_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}],"goal":{"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"var","n":"x"}},"proof":{"k":"true"}}]}"#;
    run_reject(
        "audit1_f64_nan_via_generic",
        r#"
fn probe<T>(x: T) -> T ensures result == x { x } proof { omega }
fn same<T>(x: T) -> T { x }
fn caller(z: f64) -> f64 { let nan = z / z; probe(same(nan)) }
"#,
        probe_eq_u64_trace,
    );

    // Audit 6: Generated matrix across ALL 12 integer types x ALL 11 value-production routes.
    struct TySpec {
        ty: &'static str,
        probe_def: &'static str,
        forged_trace: &'static str,
        sample_val: &'static str,
    }
    let ty_specs: &[TySpec] = &[
        TySpec {
            ty: "u8",
            probe_def: "fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }",
            forged_trace: probe_u8_u64_trace,
            sample_val: "255 as u8",
        },
        TySpec {
            ty: "u16",
            probe_def: "fn probe<T>(x: T) -> T requires x <= 65535 ensures result >= 1 { x + 1 } proof { omega }",
            forged_trace: probe_u16_u64_trace,
            sample_val: "65535 as u16",
        },
        TySpec {
            ty: "u32",
            probe_def: "fn probe<T>(x: T) -> T requires x <= 4294967295 ensures result >= 1 { x + 1 } proof { omega }",
            forged_trace: probe_u32_u64_trace,
            sample_val: "4294967295 as u32",
        },
        TySpec {
            ty: "u64",
            probe_def: "fn probe<T>(x: T) -> T requires x <= 18446744073709551615 ensures result >= 1 { x + 1 } proof { omega }",
            forged_trace: probe_u64_u128_trace,
            sample_val: "18446744073709551615 as u64",
        },
        TySpec {
            ty: "usize",
            probe_def: "fn probe<T>(x: T) -> T requires x <= 18446744073709551615 ensures result >= 1 { x + 1 } proof { omega }",
            forged_trace: probe_u64_u128_trace,
            sample_val: "18446744073709551615 as usize",
        },
        TySpec {
            ty: "i8",
            probe_def: "fn probe<T>(x: T) -> T requires x <= 10 ensures result >= 0 { x } proof { omega }",
            forged_trace: probe_signed_u64_trace,
            sample_val: "(0 - 4) as i8",
        },
        TySpec {
            ty: "i16",
            probe_def: "fn probe<T>(x: T) -> T requires x <= 10 ensures result >= 0 { x } proof { omega }",
            forged_trace: probe_signed_u64_trace,
            sample_val: "(0 - 4) as i16",
        },
        TySpec {
            ty: "i32",
            probe_def: "fn probe<T>(x: T) -> T requires x <= 10 ensures result >= 0 { x } proof { omega }",
            forged_trace: probe_signed_u64_trace,
            sample_val: "(0 - 4) as i32",
        },
        TySpec {
            ty: "i64",
            probe_def: "fn probe<T>(x: T) -> T requires x <= 10 ensures result >= 0 { x } proof { omega }",
            forged_trace: probe_signed_u64_trace,
            sample_val: "(0 - 4) as i64",
        },
        TySpec {
            ty: "isize",
            probe_def: "fn probe<T>(x: T) -> T requires x <= 10 ensures result >= 0 { x } proof { omega }",
            forged_trace: probe_signed_u64_trace,
            sample_val: "(0 - 4) as isize",
        },
        TySpec {
            ty: "u128",
            probe_def: "fn probe<T>(x: T) -> T ensures result <= 18446744073709551615 { x } proof { omega }",
            forged_trace: probe_wide128_u64_trace,
            sample_val: "18446744073709551616 as u128",
        },
        TySpec {
            ty: "i128",
            probe_def: "fn probe<T>(x: T) -> T ensures result <= 18446744073709551615 { x } proof { omega }",
            forged_trace: probe_wide128_u64_trace,
            sample_val: "18446744073709551616 as i128",
        },
    ];

    type RouteBuilder = fn(&str, &str) -> String;
    let routes: &[(&str, RouteBuilder)] = &[
        ("param", |ty, _| {
            format!("fn caller(v: {ty}) -> {ty} {{ probe(v) }}\n")
        }),
        ("let", |ty, sample| {
            format!("fn caller() -> {ty} {{ let v: {ty} = {sample}; probe(v) }}\n")
        }),
        ("generic_call", |ty, _| {
            format!("fn same<A>(x: A) -> A {{ x }}\nfn caller(v: {ty}) -> {ty} {{ let r = same(v); probe(r) }}\n")
        }),
        ("pop", |ty, sample| {
            format!(
                "fn caller() -> {ty} with {{ Alloc }} {{\n  let mut b = Buf<{ty}>::new()\n  b.push({sample})\n  let last = b.pop()\n  let r = probe(last)\n  b.free()\n  r\n}}\n"
            )
        }),
        ("index", |ty, _| {
            format!("fn caller(xs: Slice<{ty}>) -> {ty} {{ if xs.len > 0 {{ probe(xs[0]) }} else {{ 0 as {ty} }} }}\n")
        }),
        ("field", |ty, _| {
            format!("struct Boxed {{ v: {ty} }}\nfn caller(b: Boxed) -> {ty} {{ probe(b.v) }}\n")
        }),
        ("generic_struct_field", |ty, _| {
            format!("struct W<A> {{ v: A }}\nfn caller(w: W<{ty}>) -> {ty} {{ probe(w.v) }}\n")
        }),
        ("enum_payload", |ty, _| {
            format!(
                "fn caller(o: Option<{ty}>) -> {ty} {{\n  if let Some(k) = o {{ return probe(k) }}\n  0 as {ty}\n}}\n"
            )
        }),
        ("try_op", |ty, sample| {
            format!(
                "fn mk() -> Result<{ty}, u64> {{ Ok({sample}) }}\nfn caller() -> Result<{ty}, u64> {{ let q = mk()?; Ok(probe(q)) }}\n"
            )
        }),
        ("method", |ty, _| {
            format!("struct Boxed {{ v: {ty} }}\nimpl Boxed {{ fn get(self) -> {ty} {{ self.v }} }}\nfn caller(b: Boxed) -> {ty} {{ probe(b.get()) }}\n")
        }),
        ("static_method", |ty, sample| {
            format!("struct K {{ tag: u64 }}\nimpl K {{ fn mk() -> {ty} {{ {sample} }} }}\nfn caller() -> {ty} {{ probe(K::mk()) }}\n")
        }),
    ];

    let mut cases: Vec<(String, String, &'static str)> = Vec::new();
    for spec in ty_specs {
        for &(rname, builder) in routes {
            let tag = format!("mat_{}_{}", spec.ty, rname);
            let src = format!("{}\n{}", spec.probe_def, builder(spec.ty, spec.sample_val));
            cases.push((tag, src, spec.forged_trace));
        }
    }
    assert_eq!(cases.len(), 12 * 11);

    let bin = checker_bin();
    let chunk_sz = cases.len().div_ceil(4);
    std::thread::scope(|s| {
        for chunk in cases.chunks(chunk_sz) {
            let d_ref = &d;
            let bin_ref = &bin;
            s.spawn(move || {
                for (tag, src, trace) in chunk {
                    let sp = d_ref.join(format!("{tag}.fl"));
                    let tp = d_ref.join(format!("{tag}.json"));
                    std::fs::write(&sp, src).unwrap();
                    std::fs::write(&tp, trace).unwrap();
                    let out = Command::new(bin_ref)
                        .args([
                            "--source",
                            sp.to_str().unwrap(),
                            "--strict-termination",
                            tp.to_str().unwrap(),
                        ])
                        .output()
                        .unwrap();
                    let comb = format!(
                        "{}{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                    assert!(
                        !out.status.success(),
                        "[{tag}] standalone checker UNSOUNDLY accepted forged trace:\n{comb}"
                    );
                }
            });
        }
    });

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn accepts_buf_generic_constructors_both_spellings_and_preserves_lt_comparisons() {
    let d = tmp_dir("buf_angled_accept");

    // Valid trace for `fn id<T>(x: T) -> T ensures result == x { x } proof { omega }` at u64.
    let id_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"id$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}],"goal":{"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"var","n":"x"}},"proof":{"k":"true"}}]}"#;

    // Valid trace for `fn gsz<T>(b: Slice<T>) -> usize ensures result == b.len { b.len } proof { omega }` at u64.
    let gsz_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"gsz$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{"b":["0","18446744073709551615"]},"hyps":[{"k":"ge","a":{"k":"len","a":"b"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"len","a":"b"},"b":{"k":"int","v":"18446744073709551615"}}],"goal":{"k":"eq","a":{"k":"len","a":"b"},"b":{"k":"len","a":"b"}},"proof":{"k":"true"}}]}"#;

    let ctors = [
        ("angled_new", "Buf<u64>::new()"),
        ("angled_with_cap", "Buf<u64>::with_cap(4)"),
        ("angled_zeros", "Buf<u64>::zeros(4)"),
        ("turbo_new", "Buf::<u64>::new()"),
        ("turbo_with_cap", "Buf::<u64>::with_cap(4)"),
        ("turbo_zeros", "Buf::<u64>::zeros(4)"),
    ];

    for (tag, ctor) in ctors {
        // 1. Unproven generic callee `sz<T>(b: Slice<T>)` alongside a called proven generic `id<T>`
        //    plus `<` / `>` / `>>` comparisons to verify `lookahead_angled_path` never misreads `<`.
        let src_unproven = format!(
            "fn id<T>(x: T) -> T ensures result == x {{ x }} proof {{ omega }}\n\
             fn sz<T>(b: Slice<T>) -> usize {{ b.len }}\n\
             fn main() with {{ Alloc, Fs }} {{\n\
               let a: u64 = 1\n\
               let c: u64 = 8\n\
               let cmp1: bool = a < c && c > a\n\
               let cmp2: bool = a < c >> 1\n\
               let mut b = {ctor}\n\
               let n = sz(b.as_slice()) as u64\n\
               let y = id(n)\n\
               if cmp1 && cmp2 {{ Fs.print_u64(y) }}\n\
               b.free()\n\
             }}\n"
        );
        let sp = d.join(format!("unproven_{tag}.fl"));
        let tp = d.join(format!("unproven_{tag}.json"));
        std::fs::write(&sp, &src_unproven).unwrap();
        std::fs::write(&tp, id_u64_trace).unwrap();
        let out = Command::new(checker_bin())
            .args(["--source", sp.to_str().unwrap(), "--strict-termination", tp.to_str().unwrap()])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            out.status.success(),
            "[unproven_{tag}] valid `{ctor}` program should be accepted by strict checker:\n{comb}"
        );

        // 2. Proven generic callee `gsz<T>(b: Slice<T>)` called directly with `b.as_slice()`.
        let src_proven = format!(
            "fn gsz<T>(b: Slice<T>) -> usize ensures result == b.len {{ b.len }} proof {{ omega }}\n\
             fn main() with {{ Alloc, Fs }} {{\n\
               let a: u64 = 1\n\
               let c: u64 = 8\n\
               let cmp1: bool = a < c && c > a\n\
               let mut b = {ctor}\n\
               let n = gsz(b.as_slice()) as u64\n\
               if cmp1 {{ Fs.print_u64(n) }}\n\
               b.free()\n\
             }}\n"
        );
        let sp2 = d.join(format!("proven_{tag}.fl"));
        let tp2 = d.join(format!("proven_{tag}.json"));
        std::fs::write(&sp2, &src_proven).unwrap();
        std::fs::write(&tp2, gsz_u64_trace).unwrap();
        let out2 = Command::new(checker_bin())
            .args(["--source", sp2.to_str().unwrap(), "--strict-termination", tp2.to_str().unwrap()])
            .output()
            .unwrap();
        let comb2 = format!(
            "{}{}",
            String::from_utf8_lossy(&out2.stdout),
            String::from_utf8_lossy(&out2.stderr)
        );
        assert!(
            out2.status.success(),
            "[proven_{tag}] valid `{ctor}` program should be accepted by strict checker:\n{comb2}"
        );
    }

    // 3. Unknown type still fails closed (`Buf::new()` without explicit type annotation or type args).
    let src_unknown = "\
fn gsz<T>(b: Slice<T>) -> usize ensures result == b.len { b.len } proof { omega }
fn main() with { Alloc, Fs } {
  let mut b = Buf::new()
  Fs.print_u64(gsz(b.as_slice()) as u64)
  b.free()
}
";
    let spu = d.join("unknown_buf.fl");
    let tpu = d.join("unknown_buf.json");
    std::fs::write(&spu, src_unknown).unwrap();
    std::fs::write(&tpu, gsz_u64_trace).unwrap();
    let outu = Command::new(checker_bin())
        .args(["--source", spu.to_str().unwrap(), "--strict-termination", tpu.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !outu.status.success(),
        "unknown `Buf::new()` type arg MUST still fail closed"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn audit_567e4d9_fix1_range_prod_and_count_soundness_standalone_checker() {
    let d = tmp_dir("fix1_range_prod_chk");

    let spec_defs = r#"
pub spec fn slice_prod(xs: Slice<u64>, lo: usize, hi: usize) -> u64 {
  let mut p: u64 = 1
  for i in lo..hi {
    if i < xs.len {
      p = p * xs[i]
    }
  }
  p
}
pub spec fn slice_count(xs: Slice<u64>, needle: u64) -> usize {
  let mut c: usize = 0
  for i in 0..xs.len {
    if xs[i] == needle {
      c = c + 1
    }
  }
  c
}
"#;

    // Forged trace emitted by the OLD unsound prover (where `b[0] = x` left `RangeProd(b, 0, 1)`
    // untouched, so `goal` was simply `0 >= 0 && 0 < b.len && b.len == 1 && RangeProd(b,0,1) == 1`).
    // Notice this trace IS internally valid according to Farkas (the checker's own proof kernel
    // verifies it!), so ONLY source-binding VC regeneration rejecting stale `RangeProd` catches it!
    let forged_old_rp_trace = r#"{
      "format": "flint-proof-trace-v1",
      "kernel": "flint-vcg-omega-v6",
      "source": "bad.fl",
      "vcs": [{
        "kind": "fn",
        "item": "f",
        "obligation": "entry_and_postcondition",
        "arr_bounds": {"b": ["0", "18446744073709551615"]},
        "hyps": [
          {"k":"ge","a":{"k":"len","a":"b"},"b":{"k":"int","v":"0"}},
          {"k":"le","a":{"k":"len","a":"b"},"b":{"k":"int","v":"18446744073709551615"}},
          {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
          {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},
          {"k":"and","fs":[
            {"k":"eq","a":{"k":"len","a":"b"},"b":{"k":"int","v":"1"}},
            {"k":"eq","a":{"k":"rp","a":"b","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}
          ]}
        ],
        "goal": {"k":"and","fs":[
          {"k":"lt","a":{"k":"int","v":"0"},"b":{"k":"len","a":"b"}},
          {"k":"eq","a":{"k":"len","a":"b"},"b":{"k":"int","v":"1"}},
          {"k":"eq","a":{"k":"rp","a":"b","lo":{"k":"int","v":"0"},"hi":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}
        ]},
        "proof": {"k":"split_and","subs":[
          {"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[4,"-1"],[6,"1"]]}}},
          {"k":"assumed"},
          {"k":"assumed"}
        ]}
      }]
    }"#;

    let forged_tr_path = d.join("forged_old_rp.json");
    std::fs::write(&forged_tr_path, forged_old_rp_trace).unwrap();

    // First verify the forged trace is internally self-consistent WITHOUT `--source`
    // (proving that `--source` VC regeneration is what actually catches it!).
    let unbound = Command::new(checker_bin())
        .arg(&forged_tr_path)
        .output()
        .unwrap();
    assert!(
        unbound.status.success(),
        "sanity check: forged trace should be internally valid without --source:\n{}{}",
        String::from_utf8_lossy(&unbound.stdout),
        String::from_utf8_lossy(&unbound.stderr)
    );

    // Every single one of these false programs MUST be rejected by standalone `flint-check-proof --source`!
    let false_cases: &[(&str, &str)] = &[
        (
            "rp_write_const_idx",
            "fn f(inout b: Buf<u64>, x: u64) requires b.len == 1 && slice_prod(b, 0, 1) == 1 ensures b.len == 1 && slice_prod(b, 0, 1) == 1 { b[0] = x } proof { omega }",
        ),
        (
            "rp_write_old_eq",
            "fn f(inout b: Buf<u64>, i: usize, x: u64) requires i < b.len ensures slice_prod(b, 0, b.len) == slice_prod(old(b), 0, b.len) { b[i] = x } proof { omega }",
        ),
        (
            "rp_struct_field_write",
            "linear struct S { b: Buf<u64> }\nfn f(inout s: S, x: u64) requires s.b.len == 1 && slice_prod(s.b, 0, 1) == 1 ensures s.b.len == 1 && slice_prod(s.b, 0, 1) == 1 { s.b[0] = x } proof { omega }",
        ),
        (
            "rp_push",
            "fn f(inout b: Buf<u64>, x: u64) with { Alloc } requires b.len == 1 && slice_prod(b, 0, 1) == 1 ensures slice_prod(b, 0, b.len) == 1 { b.push(x) } proof { omega }",
        ),
        (
            "rp_pop_push",
            "fn f(inout b: Buf<u64>, x: u64) with { Alloc } requires b.len == 1 && slice_prod(b, 0, 1) == 1 ensures b.len == 1 && slice_prod(b, 0, 1) == 1 { let _ = b.pop(); b.push(x) } proof { omega }",
        ),
        (
            "rp_loop",
            "fn f(inout b: Buf<u64>, x: u64) requires b.len == 1 && slice_prod(b, 0, 1) == 1 ensures b.len == 1 && slice_prod(b, 0, 1) == 1 { let mut k: usize = 0; while k < 1 invariant k <= 1 && b.len == 1 decreases 1 - k { b[0] = x; k = k + 1 } } proof { omega }",
        ),
        (
            "rp_inout_call",
            "fn clobber(inout b: Buf<u64>, x: u64) requires b.len == 1 ensures b.len == 1 { b[0] = x } proof { omega }\nfn f(inout b: Buf<u64>, x: u64) requires b.len == 1 && slice_prod(b, 0, 1) == 1 ensures b.len == 1 && slice_prod(b, 0, 1) == 1 { clobber(inout b, x) } proof { omega }",
        ),
        (
            "rc_write",
            "fn f(inout b: Buf<u64>, x: u64) requires b.len == 1 && slice_count(b, 7) == 1 ensures b.len == 1 && slice_count(b, 7) == 1 { b[0] = x } proof { omega }",
        ),
        (
            "rc_push",
            "fn f(inout b: Buf<u64>, x: u64) with { Alloc } requires b.len == 1 && slice_count(b, 7) == 0 ensures slice_count(b, 7) == 0 { b.push(x) } proof { omega }",
        ),
        (
            "rc_pop_push",
            "fn f(inout b: Buf<u64>, x: u64) with { Alloc } requires b.len == 1 && slice_count(b, 7) == 1 ensures b.len == 1 && slice_count(b, 7) == 1 { let _ = b.pop(); b.push(x) } proof { omega }",
        ),
        (
            "rc_loop",
            "fn f(inout b: Buf<u64>, x: u64) requires b.len == 1 && slice_count(b, 7) == 1 ensures b.len == 1 && slice_count(b, 7) == 1 { let mut k: usize = 0; while k < 1 invariant k <= 1 && b.len == 1 decreases 1 - k { b[0] = x; k = k + 1 } } proof { omega }",
        ),
        (
            "rc_inout_call",
            "fn clobber(inout b: Buf<u64>, x: u64) requires b.len == 1 ensures b.len == 1 { b[0] = x } proof { omega }\nfn f(inout b: Buf<u64>, x: u64) requires b.len == 1 && slice_count(b, 7) == 1 ensures b.len == 1 && slice_count(b, 7) == 1 { clobber(inout b, x) } proof { omega }",
        ),
    ];

    for (tag, body) in false_cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, format!("{spec_defs}\n{body}\n")).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                forged_tr_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "[{tag}] standalone checker UNSOUNDLY accepted forged trace:\n{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn audit_item4_unused_generic_proven_fns_standalone_checker_positive_and_negative() {
    let d = tmp_dir("audit_item4_unused_generic");

    // Positive: unused generic `id<T>`, `id_stmt<T>`, `first<T>`, `mk_buf<T>`, `push_one<T>`, `pop_one<T>`
    let pos_src = r#"
fn id<T>(x: T) -> T ensures result == x { x } proof { omega }
fn id_stmt<T>(x: T) -> T ensures result == x { let y = x; y } proof { omega }
fn first<T>(xs: Slice<T>) -> T requires xs.len > 0 ensures result == xs[0] { xs[0] } proof { omega }
fn mk_buf<T>() -> Buf<T> with { Alloc } ensures result.len == 0 { Buf<T>::new() } proof { omega }
fn push_one<T>(inout b: Buf<T>, x: T) with { Alloc } requires b.len < 100 ensures b.len == old(b).len + 1 { b.push(x) } proof { omega }
fn pop_one<T>(inout b: Buf<T>) -> T requires b.len > 0 ensures b.len + 1 == old(b).len { b.pop() } proof { omega }
fn main() {}
"#;
    let pos_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v7","source":"pos.fl","vcs":[
{"kind":"fn","item":"id","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[],"goal":{"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"var","n":"x"}},"proof":{"k":"true"}},
{"kind":"fn","item":"id_stmt","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[],"goal":{"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"var","n":"x"}},"proof":{"k":"true"}},
{"kind":"fn","item":"first","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"len","a":"xs"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"len","a":"xs"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"gt","a":{"k":"len","a":"xs"},"b":{"k":"int","v":"0"}}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"int","v":"0"},"b":{"k":"int","v":"0"}},{"k":"lt","a":{"k":"int","v":"0"},"b":{"k":"len","a":"xs"}},{"k":"eq","a":{"k":"sel","a":"xs","i":{"k":"int","v":"0"}},"b":{"k":"sel","a":"xs","i":{"k":"int","v":"0"}}}]},"proof":{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}}},
{"kind":"fn","item":"mk_buf","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[],"goal":{"k":"imp","a":{"k":"eq","a":{"k":"len","a":"result__havoc_1"},"b":{"k":"int","v":"0"}},"b":{"k":"eq","a":{"k":"len","a":"result__havoc_1"},"b":{"k":"int","v":"0"}}},"proof":{"k":"intro_imp","sub":{"k":"assumed"}}},
{"kind":"fn","item":"push_one","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"len","a":"b"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"len","a":"b"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"len","a":"__old_b"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"len","a":"__old_b"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"lt","a":{"k":"len","a":"b"},"b":{"k":"int","v":"100"}}],"goal":{"k":"and","fs":[{"k":"lt","a":{"k":"len","a":"b"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"eq","a":{"k":"add","a":{"k":"len","a":"b"},"b":{"k":"int","v":"1"}},"b":{"k":"add","a":{"k":"len","a":"b"},"b":{"k":"int","v":"1"}}}]},"proof":{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[4,"1"],[5,"1"]]}}}},
{"kind":"fn","item":"pop_one","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"len","a":"b"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"len","a":"b"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"len","a":"__old_b"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"len","a":"__old_b"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"gt","a":{"k":"len","a":"b"},"b":{"k":"int","v":"0"}}],"goal":{"k":"and","fs":[{"k":"gt","a":{"k":"len","a":"b"},"b":{"k":"int","v":"0"}},{"k":"eq","a":{"k":"add","a":{"k":"sub","a":{"k":"len","a":"b"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}},"b":{"k":"len","a":"b"}}]},"proof":{"k":"assumed"}}
]}"#;
    let pos_fl = d.join("pos.fl");
    let pos_tr = d.join("pos.json");
    std::fs::write(&pos_fl, pos_src).unwrap();
    std::fs::write(&pos_tr, pos_trace).unwrap();
    let out = Command::new(checker_bin())
        .args([
            "--source",
            pos_fl.to_str().unwrap(),
            "--strict-termination",
            pos_tr.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let comb = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && comb.starts_with("OK (source-bound):"),
        "expected strict checker to accept parametrically valid unused generic fns, got:\n{comb}"
    );

    // Negative: width-dependent ops on abstract `T` & false parametric claims must be rejected cleanly
    let neg_cases: &[(&str, &str, &str, Option<&str>)] = &[
        (
            "inc_t",
            "fn f<T>(x: T) -> T requires x < 100 ensures result == x + 1 { x + 1 } proof { omega }\nfn main() {}\n",
            "cannot determine integer width",
            Some("abstract type parameter"),
        ),
        (
            "cmp_t",
            "fn f<T>(x: T, y: T) -> T ensures result >= x { if x < y { y } else { x } } proof { omega }\nfn main() {}\n",
            "cannot determine integer width",
            Some("abstract type parameter"),
        ),
        (
            "neg_t",
            "fn f<T>(x: T) -> T ensures result == -x { -x } proof { omega }\nfn main() {}\n",
            "cannot determine integer width",
            Some("abstract type parameter"),
        ),
        (
            "false_nonneg",
            "fn f<T>(x: T) -> T ensures result >= 0 { x } proof { omega }\nfn main() {}\n",
            "source-binding FAIL",
            None,
        ),
        (
            "false_id",
            "fn f<T>(x: T, y: T) -> T ensures result == y { x } proof { omega }\nfn main() {}\n",
            "source-binding FAIL",
            None,
        ),
        (
            "false_oob",
            "fn f<T>(xs: Slice<T>) -> T ensures result == xs[0] { xs[0] } proof { omega }\nfn main() {}\n",
            "source-binding FAIL",
            None,
        ),
    ];
    let forged_tr = d.join("forged_f.json");
    std::fs::write(
        &forged_tr,
        r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v7","source":"f.fl","vcs":[{"kind":"fn","item":"f","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[],"goal":{"k":"T"},"proof":{"k":"true"}}]}"#,
    )
    .unwrap();
    for &(tag, src, must_contain, also_contain) in neg_cases {
        let sp = d.join(format!("{tag}.fl"));
        std::fs::write(&sp, src).unwrap();
        let out = Command::new(checker_bin())
            .args([
                "--source",
                sp.to_str().unwrap(),
                "--strict-termination",
                forged_tr.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "[{tag}] standalone checker MUST reject forged trace, got:\n{comb}"
        );
        assert!(
            !comb.contains("unsupported expression statement"),
            "[{tag}] confusing error message must never appear:\n{comb}"
        );
        assert!(
            comb.contains(must_contain),
            "[{tag}] expected `{must_contain}` in rejection:\n{comb}"
        );
        if let Some(extra) = also_contain {
            assert!(
                comb.contains(extra),
                "[{tag}] expected `{extra}` in rejection:\n{comb}"
            );
        }
    }
}

#[test]
fn const_in_proofs_source_binding_soundness() {
    // Independent standalone `flint-check-proof --source --strict-termination` tests:
    // 1. Positive: valid trace using top-level `const` values (including expressions, signed neg,
    //    bool const, theorem, imported const) is accepted.
    // 2. Negative: forged traces trying to exploit shadowed params/foralls, mismatched const
    //    values, or overflowing consts are REJECTED by source-binding VC regeneration.
    let d = tmp_dir("item5_consts");

    // --- Positive 1: const in theorem with exact regenerated VCs ---
    let defs_p = d.join("defs.fl");
    std::fs::write(&defs_p, "pub const LIMIT: u64 = 100\npub const NEXT: u64 = LIMIT + 1\n").unwrap();
    let ok_src = d.join("ok.fl");
    std::fs::write(
        &ok_src,
        r#"use "defs.fl"
const NEG: i64 = -10
const FLAG: bool = true

theorem check_consts(x: u64)
    requires FLAG
    requires x < LIMIT
    ensures x + 1 <= 100
    ensures x + 1 < NEXT
    ensures NEG == -10
{
    omega
}
"#,
    )
    .unwrap();

    // Trace emitted by `flint explain --proof --strict-termination --emit-proof-trace` on ok.fl.
    let ok_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v7","compiler":"6c47cce88bf750398f0b7e3f5f486196","source":"ok.fl","source_sha256":"697e4b27239fbc18879d3315fbd9d2362dc9dfe897129c8254c489acec1d8cce","vcs":[{"kind":"theorem","item":"check_consts","obligation":"goal","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"T"},{"k":"lt","a":{"k":"var","n":"x"},"b":{"k":"int","v":"100"}}],"goal":{"k":"and","fs":[{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"100"}},{"k":"lt","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"101"}},{"k":"eq","a":{"k":"int","v":"-10"},"b":{"k":"sub","a":{"k":"int","v":"0"},"b":{"k":"int","v":"10"}}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}}]}}]}"#;
    let ok_tr = d.join("ok.json");
    std::fs::write(&ok_tr, ok_trace).unwrap();
    let ok_out = Command::new(checker_bin())
        .args([
            ok_tr.to_str().unwrap(),
            "--source",
            ok_src.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .unwrap();
    assert!(
        ok_out.status.success(),
        "valid const theorem trace must be accepted:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );

    // --- Negative 1: forged trace assuming param `K` was substituted as `const K = 5` ---
    let shadow_param_src = d.join("shadow_param.fl");
    std::fs::write(
        &shadow_param_src,
        "const K: u64 = 5\nfn f(K: u64) -> u64 ensures result == 5 { K } proof { omega }\n",
    )
    .unwrap();
    let forged_const_sub_trace = r#"{
      "format": "flint-proof-trace-v1",
      "kernel": "flint-vcg-omega-v6",
      "source": "shadow_param.fl",
      "vcs": [{
        "kind": "fn",
        "item": "f",
        "obligation": "entry_and_postcondition",
        "arr_bounds": {},
        "hyps": [
          {"k":"ge","a":{"k":"var","n":"K"},"b":{"k":"int","v":"0"}},
          {"k":"le","a":{"k":"var","n":"K"},"b":{"k":"int","v":"18446744073709551615"}}
        ],
        "goal": {"k":"true"},
        "proof": {"k":"true"}
      }]
    }"#;
    let forged_tr = d.join("forged_shadow_param.json");
    std::fs::write(&forged_tr, forged_const_sub_trace).unwrap();
    let rej1 = Command::new(checker_bin())
        .args([
            forged_tr.to_str().unwrap(),
            "--source",
            shadow_param_src.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .unwrap();
    assert!(
        !rej1.status.success(),
        "UNSOUND: standalone checker substituted const K=5 over shadowed param K!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&rej1.stdout),
        String::from_utf8_lossy(&rej1.stderr)
    );

    // --- Negative 2: forged trace assuming `forall K` binder was substituted as `const K = 5` ---
    let shadow_fa_src = d.join("shadow_fa.fl");
    std::fs::write(
        &shadow_fa_src,
        "const K: u64 = 5\ntheorem t(n: usize) requires n == 10 ensures forall K in 0..n: K == 5 { omega }\n",
    )
    .unwrap();
    let forged_fa_trace = r#"{
      "format": "flint-proof-trace-v1",
      "kernel": "flint-vcg-omega-v6",
      "source": "shadow_fa.fl",
      "vcs": [{
        "kind": "theorem",
        "item": "t",
        "obligation": "goal",
        "arr_bounds": {},
        "hyps": [
          {"k":"ge","a":{"k":"var","n":"n"},"b":{"k":"int","v":"0"}},
          {"k":"le","a":{"k":"var","n":"n"},"b":{"k":"int","v":"18446744073709551615"}},
          {"k":"eq","a":{"k":"var","n":"n"},"b":{"k":"int","v":"10"}}
        ],
        "goal": {"k":"forall","v":"K","lo":{"k":"int","v":"0"},"hi":{"k":"var","n":"n"},"b":{"k":"true"}},
        "proof": {"k":"true"}
      }]
    }"#;
    let forged_fa_tr = d.join("forged_fa.json");
    std::fs::write(&forged_fa_tr, forged_fa_trace).unwrap();
    let rej2 = Command::new(checker_bin())
        .args([
            forged_fa_tr.to_str().unwrap(),
            "--source",
            shadow_fa_src.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .unwrap();
    assert!(
        !rej2.status.success(),
        "UNSOUND: standalone checker substituted const K=5 over forall binder K!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&rej2.stdout),
        String::from_utf8_lossy(&rej2.stderr)
    );

    // --- Negative 3: forged trace claiming `LIMIT == 100` when source has `const LIMIT: u64 = 200` ---
    let stale_src = d.join("stale.fl");
    std::fs::write(
        &stale_src,
        "const LIMIT: u64 = 200\ntheorem check_consts(x: u64) requires x < LIMIT ensures x + 1 <= 100 { omega }\n",
    )
    .unwrap();
    let rej3 = Command::new(checker_bin())
        .args([
            ok_tr.to_str().unwrap(),
            "--source",
            stale_src.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .unwrap();
    assert!(
        !rej3.status.success(),
        "UNSOUND: standalone checker accepted trace for LIMIT=100 against source with LIMIT=200!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&rej3.stdout),
        String::from_utf8_lossy(&rej3.stderr)
    );

    // --- Negative 4: fail-closed on overflowing const (`const BAD: u8 = 255 + 1`) ---
    let ovf_src = d.join("ovf.fl");
    std::fs::write(
        &ovf_src,
        "const BAD: u8 = 255 + 1\ntheorem t() ensures BAD == 256 { omega }\n",
    )
    .unwrap();
    let forged_ovf = r#"{
      "format": "flint-proof-trace-v1",
      "kernel": "flint-vcg-omega-v6",
      "source": "ovf.fl",
      "vcs": [{
        "kind": "theorem",
        "item": "t",
        "obligation": "goal",
        "arr_bounds": {},
        "hyps": [],
        "goal": {"k":"true"},
        "proof": {"k":"true"}
      }]
    }"#;
    let ovf_tr = d.join("ovf.json");
    std::fs::write(&ovf_tr, forged_ovf).unwrap();
    let rej4 = Command::new(checker_bin())
        .args([
            ovf_tr.to_str().unwrap(),
            "--source",
            ovf_src.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .unwrap();
    assert!(
        !rej4.status.success(),
        "UNSOUND: standalone checker evaluated overflowing u8 const!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&rej4.stdout),
        String::from_utf8_lossy(&rej4.stderr)
    );

    let _ = std::fs::remove_dir_all(&d);
}

/// `tests/forged` has programs with a false contract, and traces that an earlier prover made for
/// them. The earlier checker had the same errors and accepted these traces. The checker must refuse
/// them alone, without the prover.
#[test]
fn rejects_traces_of_false_contracts_from_an_earlier_prover() {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/forged");
    let mismatch = "missing or mismatched proof obligation";
    for (name, reason) in [
        ("swap", mismatch),
        ("whole_array", mismatch),
        ("loop_array", mismatch),
        ("name", "the name `p__f_x` contains `__`"),
    ] {
        let source = d.join(format!("{name}.fl"));
        let out = Command::new(checker_bin())
            .arg(d.join(format!("{name}.json")))
            .arg("--source")
            .arg(&source)
            .output()
            .unwrap();
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(!out.status.success() && text.contains(reason), "{name}\n{text}");
    }
}
