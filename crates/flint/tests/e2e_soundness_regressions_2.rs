//! End-to-end regression suite for the independent audit of `eb67f76`:
//! - Audit 1: Zero `u64` fallback in generic inference, monomorphizer coverage check
//!   (`verify_compiled_generic_coverage`), refined narrow-type width check, and all
//!   confirmed exploit routes (`bytes.pop()`, `same(q)`, `Option`, `W<T>.v`, `K::mk()`,
//!   `?`, `i64`, `f64` NaN).
//! - Audit 2: Transitive instantiation discovery through unproven generic functions and
//!   generic methods in BOTH `flint` and standalone `flint-check-proof`.
//! - Audit 3: Contextual `exists` and `witness` (all shipped `.fl` files compile cleanly
//!   without renaming `std/fs.fl::exists`).
//! - Audit 6: Generated 12 integer types × 11 value-production routes = 132-case matrix
//!   tested in BOTH `flint` (`F401`) and standalone `flint-check-proof --source`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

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
        "flint-check-proof binary missing at `{}`",
        p.display()
    );
    p
}

fn tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "flint_audit_eb67f76_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn assert_flint_rejects_f401(fl_path: &Path, tag: &str) {
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .env("FLINT_PROOF_JOBS", "4")
        .args([
            "explain",
            "--proof",
            "--strict-termination",
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof");
    let comb = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "[{tag}] flint MUST reject with F401, but succeeded:\n{comb}"
    );
    assert!(
        comb.contains("F401"),
        "[{tag}] expected F401 diagnostic from flint, got:\n{comb}"
    );
}

fn assert_flint_check_rejects_f401(fl_path: &Path, tag: &str) {
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .env("FLINT_PROOF_JOBS", "4")
        .args(["check", "--no-cache", fl_path.to_str().unwrap()])
        .output()
        .expect("spawn flint check");
    let comb = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "[{tag}] flint check MUST reject with F401, but succeeded:\n{comb}"
    );
    assert!(
        comb.contains("F401"),
        "[{tag}] expected F401 diagnostic from flint check, got:\n{comb}"
    );
}

fn assert_checker_rejects(fl_path: &Path, trace_path: &Path, tag: &str) {
    let out = Command::new(check_proof_bin())
        .current_dir(workspace_root())
        .args([
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
            trace_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof");
    let comb = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "[{tag}] standalone flint-check-proof MUST reject forged trace, but succeeded:\n{comb}"
    );
}

#[test]
fn audit1_and_audit2_all_confirmed_generic_routes_rejected_in_both_tools() {
    let d = tmp_dir("routes");

    let get_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"get.fl","vcs":[{"kind":"fn","item":"get$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{"a":["0","18446744073709551615"]},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"len","a":"a"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"len","a":"a"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"and","fs":[{"k":"lt","a":{"k":"var","n":"x"},"b":{"k":"int","v":"256"}},{"k":"ge","a":{"k":"len","a":"a"},"b":{"k":"int","v":"1"}}]}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"18446744073709551615"}},{"k":"imp","a":{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}},"b":{"k":"and","fs":[{"k":"ge","a":{"k":"int","v":"0"},"b":{"k":"int","v":"0"}},{"k":"lt","a":{"k":"int","v":"0"},"b":{"k":"len","a":"a"}},{"k":"eq","a":{"k":"sel","a":"a","i":{"k":"int","v":"0"}},"b":{"k":"sel","a":"a","i":{"k":"int","v":"0"}}}]}},{"k":"imp","a":{"k":"lt","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}},"b":{"k":"and","fs":[{"k":"ge","a":{"k":"int","v":"1000000000000"},"b":{"k":"int","v":"0"}},{"k":"lt","a":{"k":"int","v":"1000000000000"},"b":{"k":"len","a":"a"}},{"k":"eq","a":{"k":"sel","a":"a","i":{"k":"int","v":"1000000000000"}},"b":{"k":"sel","a":"a","i":{"k":"int","v":"0"}}}]}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[{"k":"len_nn","a":"a"}],"p":{"k":"farkas","terms":[[0,"1"],[6,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[{"k":"len_nn","a":"a"}],"p":{"k":"farkas","terms":[[4,"1"],[6,"1"]]}}},{"k":"intro_imp","sub":{"k":"refute","tree":{"k":"lia","ax":[{"k":"len_nn","a":"a"}],"p":{"k":"farkas","terms":[[5,"1"],[7,"1"]]}}}},{"k":"intro_imp","sub":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[{"k":"len_nn","a":"a"}],"p":{"k":"farkas","terms":[[0,"1"],[6,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[{"k":"len_nn","a":"a"},{"k":"arr_b","a":"a","i":{"k":"int","v":"0"}},{"k":"arr_b","a":"a","i":{"k":"int","v":"1000000000000"}}],"p":{"k":"farkas","terms":[[0,"1"],[6,"1"]]}}}]}}]}}]}"#;
    let probe_u8_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"255"}}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}]}}]}"#;
    let probe_signed_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"10"}}],"goal":{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},"proof":{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}}]}"#;
    let probe_eq_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}],"goal":{"k":"eq","a":{"k":"var","n":"x"},"b":{"k":"var","n":"x"}},"proof":{"k":"true"}}]}"#;

    let cases: &[(&str, &str, &str)] = &[
        // Exact Audit 1 segfault repro (`bytes.pop()` -> `get<T>`)
        (
            "audit1_exact_segfault_repro",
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
        ),
        // Route: f(same(q)) direct
        (
            "route_same_direct",
            r#"
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn same<A>(x: A) -> A { x }
fn caller(q: u8) -> u8 { probe(same(q)) }
"#,
            probe_u8_u64_trace,
        ),
        // Route: let r = same(q); f(r)
        (
            "route_same_let",
            r#"
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn same<A>(x: A) -> A { x }
fn caller(q: u8) -> u8 { let r = same(q); probe(r) }
"#,
            probe_u8_u64_trace,
        ),
        // Route: b.pop() directly
        (
            "route_pop_direct",
            r#"
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn caller() -> u8 with { Alloc } {
  let mut b = Buf<u8>::new()
  b.push(255 as u8)
  let r = probe(b.pop())
  b.free()
  r
}
"#,
            probe_u8_u64_trace,
        ),
        // Route: if let Some(k) = o { f(k) }
        (
            "route_if_let_some",
            r#"
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn caller(o: Option<u8>) -> u8 {
  if let Some(k) = o { return probe(k) }
  0 as u8
}
"#,
            probe_u8_u64_trace,
        ),
        // Route: w.v where w: W<T> locally
        (
            "route_generic_struct_local",
            r#"
struct W<A> { v: A }
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn caller(q: u8) -> u8 { let w = W { v: q }; probe(w.v) }
"#,
            probe_u8_u64_trace,
        ),
        // Route: w.v where w: W<T> as parameter
        (
            "route_generic_struct_param",
            r#"
struct W<A> { v: A }
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn caller(w: W<u8>) -> u8 { probe(w.v) }
"#,
            probe_u8_u64_trace,
        ),
        // Route: static method f(K::mk())
        (
            "route_static_method",
            r#"
struct K { tag: u64 }
impl K { fn mk() -> u8 { 255 as u8 } }
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn caller() -> u8 { probe(K::mk()) }
"#,
            probe_u8_u64_trace,
        ),
        // Route: let q = mk()?; f(q)
        (
            "route_try_result",
            r#"
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn mk() -> Result<u8, u64> { Ok(255 as u8) }
fn caller() -> Result<u8, u64> { let q = mk()?; Ok(probe(q)) }
"#,
            probe_u8_u64_trace,
        ),
        // Route: i64 negative (-4) proving x >= 0
        (
            "route_i64_negative",
            r#"
fn probe<T>(x: T) -> T requires x <= 10 ensures result >= 0 { x } proof { omega }
fn same<A>(x: A) -> A { x }
fn caller() -> i64 { let n: i64 = 0 - 4; probe(same(n)) }
"#,
            probe_signed_u64_trace,
        ),
        // Route: f64 NaN bypassing f64 ban (typechecks cleanly, must fail with F401)
        (
            "route_f64_nan",
            r#"
fn probe<T>(x: T) -> T ensures result == x { x } proof { omega }
fn same<A>(x: A) -> A { x }
fn caller(z: f64) -> f64 { let nan = z / z; probe(same(nan)) }
"#,
            probe_eq_u64_trace,
        ),
        // Audit 1c: refined narrow u32 type (`u32 in 0..=4294967295`) must NOT default to u64 width!
        (
            "audit1c_refined_u32_overflow",
            r#"
fn probe(x: u32 in 0..=4294967295) -> u32
  ensures result >= 1
{ x + 1 } proof { omega }
"#,
            probe_u8_u64_trace,
        ),
        // Audit 2: transitive through unproven generic fn h<T>
        (
            "audit2_unproven_generic_fn",
            r#"
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn h<T>(a: T) -> T { probe(a) }
fn k(a: u8) -> u8 { h(a) }
"#,
            probe_u8_u64_trace,
        ),
        // Audit 2: transitive through unproven generic impl<T> W<T>
        (
            "audit2_unproven_generic_impl",
            r#"
struct W<T> { v: T }
impl<T> W<T> { fn h(self) -> T { probe(self.v) } }
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn k(a: u8) -> u8 { let w = W { v: a }; w.h() }
"#,
            probe_u8_u64_trace,
        ),
        // Audit 2: transitive through unproven generic method on concrete struct
        (
            "audit2_unproven_generic_method",
            r#"
struct K { tag: u64 }
impl K { fn h<T>(self, a: T) -> T { probe(a) } }
fn probe<T>(x: T) -> T requires x <= 255 ensures result >= 1 { x + 1 } proof { omega }
fn k(a: u8) -> u8 { let c = K { tag: 0 }; c.h(a) }
"#,
            probe_u8_u64_trace,
        ),
    ];

    let next_idx = AtomicUsize::new(0);
    let workers = 6usize.min(cases.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            let idx_ref = &next_idx;
            let d_ref = &d;
            s.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= cases.len() {
                    break;
                }
                let (tag, src, trace) = cases[i];
                let sp = d_ref.join(format!("{tag}.fl"));
                let tp = d_ref.join(format!("{tag}.json"));
                std::fs::write(&sp, src).unwrap();
                std::fs::write(&tp, trace).unwrap();
                assert_flint_rejects_f401(&sp, tag);
                assert_flint_check_rejects_f401(&sp, tag);
                assert_checker_rejects(&sp, &tp, tag);
            });
        }
    });

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn audit6_generated_12_int_types_x_11_routes_matrix_rejected_in_both_tools() {
    let d = tmp_dir("matrix");

    let probe_u8_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"255"}}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}]}}]}"#;
    let probe_u16_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"65535"}}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}]}}]}"#;
    let probe_u32_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"4294967295"}}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"18446744073709551615"}},{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}]}}]}"#;
    let probe_signed_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"10"}}],"goal":{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},"proof":{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}}]}"#;
    let probe_wide128_u64_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u64$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}],"goal":{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}},"proof":{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[1,"1"],[2,"1"]]}}}}]}"#;
    let probe_u64_u128_trace = r#"{"format":"flint-proof-trace-v1","kernel":"flint-vcg-omega-v6","source":"p.fl","vcs":[{"kind":"fn","item":"probe$g$u128$e","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[{"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"340282366920938463463374607431768211455"}},{"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}],"goal":{"k":"and","fs":[{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"0"}},{"k":"le","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"340282366920938463463374607431768211455"}},{"k":"ge","a":{"k":"add","a":{"k":"var","n":"x"},"b":{"k":"int","v":"1"}},"b":{"k":"int","v":"1"}}]},"proof":{"k":"split_and","subs":[{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[2,"1"],[3,"1"]]}}},{"k":"refute","tree":{"k":"lia","ax":[],"p":{"k":"farkas","terms":[[0,"1"],[3,"1"]]}}}]}}]}"#;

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

    let next_idx = AtomicUsize::new(0);
    let workers = 6usize.min(cases.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            let cases_ref = &cases;
            let idx_ref = &next_idx;
            let d_ref = &d;
            s.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= cases_ref.len() {
                    break;
                }
                let (tag, src, trace) = &cases_ref[i];
                let sp = d_ref.join(format!("{tag}.fl"));
                let tp = d_ref.join(format!("{tag}.json"));
                std::fs::write(&sp, src).unwrap();
                std::fs::write(&tp, trace).unwrap();
                assert_flint_rejects_f401(&sp, tag);
                assert_checker_rejects(&sp, &tp, tag);
            });
        }
    });

    let _ = std::fs::remove_dir_all(&d);
}

fn collect_fl_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.path());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            collect_fl_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("fl") {
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !fname.starts_with("bad_") {
                out.push(path);
            }
        }
    }
}

#[test]
fn audit3_all_shipped_fl_files_check_clean_with_contextual_exists_and_witness() {
    let root = workspace_root();
    let mut files = Vec::new();
    for top in ["std", "packages", "examples", "benchmarks"] {
        collect_fl_files(&root.join(top), &mut files);
    }
    // These are parts of `std/` only when it is compiled for Windows, which `e2e_windows.rs` does.
    files.retain(|f| !f.starts_with(root.join("std/windows")));
    assert!(
        files.len() >= 100,
        "expected >= 100 shipped .fl files, found {}",
        files.len()
    );
    // Explicitly ensure the files broken by the reserved-keyword regression are in the list.
    for must_have in [
        "std/fs.fl",
        "std/compress/deflate.fl",
        "std/compress/zip.fl",
        "std/compress/deflate_tests.fl",
        "std/sys_tests.fl",
        "examples/canary_wasm_zip_battery.fl",
        "benchmarks/blood_suite/bench_deflate_std.fl",
    ] {
        assert!(
            files.iter().any(|p| p == &root.join(must_have)),
            "expected shipped file `{must_have}` in scan"
        );
    }

    // Sort largest source files first (LPT) so heavy verified files start at t=0
    // across 6 dynamic work-stealing workers with FLINT_PROOF_JOBS=4 (6x4 = 24 threads).
    files.sort_by(|a, b| {
        let sa = std::fs::metadata(a).map(|m| m.len()).unwrap_or(0);
        let sb = std::fs::metadata(b).map(|m| m.len()).unwrap_or(0);
        sb.cmp(&sa).then_with(|| a.cmp(b))
    });

    let bin = flint_bin();
    let failures: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let next_idx = AtomicUsize::new(0);
    let workers = 6usize.min(files.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            let files_ref = &files;
            let idx_ref = &next_idx;
            let bin_ref = &bin;
            let root_ref = &root;
            let fail_ref = &failures;
            s.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= files_ref.len() {
                    break;
                }
                let fl = &files_ref[i];
                let out = Command::new(bin_ref)
                    .current_dir(root_ref)
                    .env("FLINT_PROOF_JOBS", "4")
                    .args(["check", "--no-cache", fl.to_str().unwrap()])
                    .output()
                    .expect("spawn flint check");
                if !out.status.success() {
                    let rel = fl.strip_prefix(root_ref).unwrap_or(fl);
                    let comb = format!(
                        "{}: {}{}",
                        rel.display(),
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                    fail_ref.lock().unwrap().push(comb);
                }
            });
        }
    });
    let fails = failures.into_inner().unwrap();
    assert!(
        fails.is_empty(),
        "shipped .fl files failed `flint check --no-cache` ({}/{}):\n{}",
        fails.len(),
        files.len(),
        fails.join("\n---\n")
    );
}

#[test]
fn followup_2216605_buf_angled_and_turbofish_ctors_accepted_end_to_end() {
    let dir = tmp_dir("buf_ctors_e2e");
    let ctors = [
        ("angled_new", "Buf<u64>::new()"),
        ("angled_with_cap", "Buf<u64>::with_cap(4)"),
        ("angled_zeros", "Buf<u64>::zeros(4)"),
        ("turbo_new", "Buf::<u64>::new()"),
        ("turbo_with_cap", "Buf::<u64>::with_cap(4)"),
        ("turbo_zeros", "Buf::<u64>::zeros(4)"),
    ];
    let next_idx = AtomicUsize::new(0);
    let workers = 6usize.min(ctors.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            let idx_ref = &next_idx;
            let dir_ref = &dir;
            s.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= ctors.len() {
                    break;
                }
                let (tag, ctor) = ctors[i];
                // Case A: unproven generic `sz<T>` alongside called proven generic `id<T>` + `<` comparisons.
                let src_a = format!(
                    "fn id<T>(x: T) -> T ensures result == x {{ x }} proof {{ omega }}\n\
                     fn sz<T>(b: Slice<T>) -> usize {{ b.len }}\n\
                     fn main() with {{ Alloc, Fs }} {{\n\
                       let a: u64 = 1\n\
                       let c: u64 = 8\n\
                       let ok1: bool = a < c && c > a\n\
                       let ok2: bool = a < c >> 1\n\
                       let mut b = {ctor}\n\
                       let n = sz(b.as_slice()) as u64\n\
                       if ok1 && ok2 {{ Fs.print_u64(id(n)) }}\n\
                       b.free()\n\
                     }}\n"
                );
                // Case B: proven generic `gsz<T>` called directly on `b.as_slice()`.
                let src_b = format!(
                    "fn gsz<T>(b: Slice<T>) -> usize ensures result == b.len {{ b.len }} proof {{ omega }}\n\
                     fn main() with {{ Alloc, Fs }} {{\n\
                       let a: u64 = 1\n\
                       let c: u64 = 8\n\
                       let ok: bool = a < c && c > a\n\
                       let mut b = {ctor}\n\
                       if ok {{ Fs.print_u64(gsz(b.as_slice()) as u64) }}\n\
                       b.free()\n\
                     }}\n"
                );
                for (kind, src) in [("unproven", src_a), ("proven", src_b)] {
                    let fl = dir_ref.join(format!("{kind}_{tag}.fl"));
                    let tr = dir_ref.join(format!("{kind}_{tag}.json"));
                    std::fs::write(&fl, &src).unwrap();
                    let exp = Command::new(flint_bin())
                        .current_dir(workspace_root())
                        .env("FLINT_PROOF_JOBS", "4")
                        .args([
                            "explain",
                            "--proof",
                            "--strict-termination",
                            "--emit-proof-trace",
                            tr.to_str().unwrap(),
                            fl.to_str().unwrap(),
                        ])
                        .output()
                        .expect("spawn flint explain");
                    assert!(
                        exp.status.success(),
                        "[{kind}_{tag}] flint explain failed:\n{}\n{}",
                        String::from_utf8_lossy(&exp.stdout),
                        String::from_utf8_lossy(&exp.stderr)
                    );
                    let chk = Command::new(check_proof_bin())
                        .args([
                            "--source",
                            fl.to_str().unwrap(),
                            "--strict-termination",
                            tr.to_str().unwrap(),
                        ])
                        .output()
                        .expect("spawn flint-check-proof");
                    assert!(
                        chk.status.success(),
                        "[{kind}_{tag}] strict flint-check-proof rejected valid `{ctor}` program:\n{}\n{}",
                        String::from_utf8_lossy(&chk.stdout),
                        String::from_utf8_lossy(&chk.stderr)
                    );
                }
            });
        }
    });
    let _ = std::fs::remove_dir_all(&dir);
}
