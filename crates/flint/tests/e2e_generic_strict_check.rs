//! End-to-end tests:
//! Strict checker handles generic functions and `std/sort.fl` passes strict checking
//! with ZERO `--allow-unbound-fn`, binding every generic use to its concrete types.

#[path = "common/trace.rs"]
mod trace;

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
        "flint_item13_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn prove_and_strict_check(fl_path: &Path) -> (String, String) {
    let tmp = tmp_dir("chk");
    let trace_path = tmp.join("trace.json");
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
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
        "flint explain --proof --strict-termination failed on {}:\nstdout:\n{}\nstderr:\n{}",
        fl_path.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let trace_json = trace::expand(&std::fs::read_to_string(&trace_path).expect("read trace json"));
    let chk = Command::new(check_proof_bin())
        .current_dir(workspace_root())
        .args([
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
            trace_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof");
    let chk_out = String::from_utf8_lossy(&chk.stdout).to_string();
    let chk_err = String::from_utf8_lossy(&chk.stderr).to_string();
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        chk.status.success(),
        "flint-check-proof --source --strict-termination REJECTED {}:\nstdout:\n{chk_out}\nstderr:\n{chk_err}",
        fl_path.display()
    );
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "expected strict source-bound OK (zero unbound fns) for {}, got:\n{chk_out}",
        fl_path.display()
    );
    assert!(
        !chk_out.contains("NOT SOURCE-BOUND") && !chk_out.contains("unbound"),
        "unexpected unbound output for {}:\n{chk_out}",
        fl_path.display()
    );
    (trace_json, chk_out)
}

fn build_and_run_native(fl_path: &Path) -> String {
    let tmp = tmp_dir("run");
    let bin_path = tmp.join("prog_bin");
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
        .expect("spawn flint build");
    assert!(
        build.status.success(),
        "flint build failed on {}:\n{}\n{}",
        fl_path.display(),
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(&bin_path).output().expect("run compiled binary");
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        run.status.success(),
        "native execution failed on {}:\nstderr: {}",
        fl_path.display(),
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout).to_string()
}

fn check_flint_rejects_f401(fl_path: &Path) -> String {
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "explain",
            "--proof",
            "--strict-termination",
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "flint MUST reject {} with F401, but succeeded:\n{combined}",
        fl_path.display()
    );
    assert!(
        combined.contains("F401"),
        "expected F401 diagnostic for {}, got:\n{combined}",
        fl_path.display()
    );
    combined
}

fn check_standalone_rejects(fl_path: &Path, trace_json: &str) -> String {
    let tmp = tmp_dir("chk_rej");
    let tp = tmp.join("forged.json");
    std::fs::write(&tp, trace_json).unwrap();
    let out = Command::new(check_proof_bin())
        .current_dir(workspace_root())
        .args([
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
            tp.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof");
    let _ = std::fs::remove_dir_all(&tmp);
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "flint-check-proof MUST reject {}, but succeeded:\n{combined}",
        fl_path.display()
    );
    combined
}

// ============================================================================
// Positive Tests
// ============================================================================

#[test]
fn positive_std_sort_passes_strict_check_with_zero_unbound() {
    let sort_fl = workspace_root().join("std/sort.fl");
    let (_json, out) = prove_and_strict_check(&sort_fl);
    assert!(
        out.contains("[fn (source-bound)] lower_bound(s: Slice<T>, target: T) -> usize"),
        "expected source-bound lower_bound in std/sort.fl output:\n{out}"
    );
    assert!(
        out.contains("[fn (source-bound)] upper_bound(s: Slice<T>, target: T) -> usize"),
        "expected source-bound upper_bound in std/sort.fl output:\n{out}"
    );
}

#[test]
fn positive_generic_multi_type_instantiations_prove_strict_check_and_run_native() {
    let tmp = tmp_dir("pos_multi");
    let fl = tmp.join("generic_multi.fl");
    std::fs::write(
        &fl,
        r#"
fn clamp<T>(x: T, lo: T, hi: T) -> T
  requires lo <= hi
  ensures result >= lo && result <= hi
{
  if x < lo {
    return lo
  }
  if x > hi {
    return hi
  }
  x
} proof {
  omega
}

fn find_generic<T>(xs: Slice<T>, target: T) -> usize
  ensures result <= xs.len
  ensures (result < xs.len) => (xs[result] == target)
{
  let mut i: usize = 0
  while i < xs.len
    invariant i <= xs.len
    decreases xs.len - i
  {
    if cmp_ord(xs[i], target) == 0 {
      return i
    }
    i = i + 1
  }
  xs.len
} proof {
  omega
}

fn swap_or_min<T>(inout a: T, inout b: T) -> T
  ensures a <= b
  ensures result == a
  ensures (a == old(a) && b == old(b)) || (a == old(b) && b == old(a))
{
  if a > b {
    let tmp: T = a
    a = b
    b = tmp
  }
  a
} proof {
  omega
}

fn first<A, B>(a: A, _b: B) -> A
  ensures result == a
{
  a
} proof {
  omega
}

fn inc_safe<T>(x: T) -> T
  requires x < 1000
  ensures result == x + 1
{
  x + 1
} proof {
  omega
}

fn verify_all_types(
  xs8: Slice<u8>,
  xs64: Slice<u64>,
  v8: u8,
  v16: u16,
  v32: u32,
  v64: u64,
  vi64: i64,
  vsz: usize,
) -> usize
  requires xs8.len <= 1000000
  requires xs64.len <= 1000000
  requires v16 < 1000
  requires v64 < 1000
  ensures result <= xs8.len + xs64.len
{
  let c8 = clamp(v8, 10, 200)
  let c16 = clamp(v16, 0, 500)
  let c32 = clamp(v32, 1, 1000)
  let c64 = clamp(v64, 0, 999)
  let ci64 = clamp(vi64, -50, 50)
  let csz = clamp(vsz, 0, 4096)

  let mut x8: u8 = c8
  let mut y8: u8 = 100
  let _m8 = swap_or_min(inout x8, inout y8)

  let mut xi: i64 = ci64
  let mut yi: i64 = -10
  let _mi = swap_or_min(inout xi, inout yi)

  let _f1 = first(c8, c64)
  let _f2 = first(c16, c32)
  let _f3 = first(csz, ci64)

  let _inc16 = inc_safe(v16)
  let _inc64 = inc_safe(v64)

  let idx8 = find_generic(xs8, 42)
  let idx64 = find_generic(xs64, 99)
  idx8 + idx64
} proof {
  omega
}

fn main() with { Fs, Alloc } {
  let mut b8 = Buf::<u8>::new()
  b8.push(10)
  b8.push(42)
  b8.push(99)
  let mut b64 = Buf::<u64>::new()
  b64.push(5)
  b64.push(20)
  b64.push(99)
  let mut x: u64 = 70
  let mut y: u64 = 30
  let m = swap_or_min(inout x, inout y)
  let f = first(12 as u8, 999 as u64)
  let inc16 = inc_safe(500 as u16)
  let res = verify_all_types(b8.as_slice(), b64.as_slice(), 250, 12, 34, 56, -100, 10)
  b8.free()
  b64.free()
  Fs.print_u64(m)
  Fs.print_u64(f as u64)
  Fs.print_u64(inc16 as u64)
  Fs.print_u64(res)
}
"#,
    )
    .unwrap();

    let (_json, chk_out) = prove_and_strict_check(&fl);
    for expected_inst in [
        "clamp$g$u8$e",
        "clamp$g$u16$e",
        "clamp$g$u32$e",
        "clamp$g$u64$e",
        "clamp$g$i64$e",
        "clamp$g$usize$e",
        "find_generic$g$u8$e",
        "find_generic$g$u64$e",
        "swap_or_min$g$u8$e",
        "swap_or_min$g$i64$e",
        "swap_or_min$g$u64$e",
        "first$g$u8$c$u64$e",
        "first$g$u16$c$u32$e",
        "first$g$usize$c$i64$e",
        "inc_safe$g$u16$e",
        "inc_safe$g$u64$e",
    ] {
        assert!(
            chk_out.contains(&format!("[fn (source-bound)] {expected_inst}")),
            "expected concrete source-bound instantiation `{expected_inst}` in:\n{chk_out}"
        );
    }

    let stdout = build_and_run_native(&fl);
    // m = 30, f = 12, inc16 = 501, res = idx8(1) + idx64(2) = 3
    assert_eq!(stdout.trim(), "30\n12\n501\n3", "unexpected native stdout: {stdout}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn positive_verified_caller_calls_std_sort_lower_bound_at_u64_and_u8() {
    let tmp = tmp_dir("pos_sort_caller");
    let fl = tmp.join("call_sort_lb.fl");
    std::fs::write(
        &fl,
        r#"
use "std/sort.fl"

fn search_both(xs64: Slice<u64>, k64: u64, xs8: Slice<u8>, k8: u8) -> usize
  requires xs64.len <= 1000000
  requires xs8.len <= 1000000
  ensures result <= xs64.len + xs8.len
{
  let i64_idx = lower_bound(xs64, k64)
  let i8_idx = lower_bound(xs8, k8)
  i64_idx + i8_idx
} proof {
  omega
}

fn main() with { Fs, Alloc } {
  let mut b64 = Buf::<u64>::new()
  b64.push(10)
  b64.push(20)
  b64.push(30)
  b64.push(40)
  let mut b8 = Buf::<u8>::new()
  b8.push(1)
  b8.push(5)
  b8.push(9)
  b8.push(15)
  let sum = search_both(b64.as_slice(), 25, b8.as_slice(), 9)
  b64.free()
  b8.free()
  Fs.print_u64(sum)
}
"#,
    )
    .unwrap();

    let (_json, chk_out) = prove_and_strict_check(&fl);
    assert!(
        chk_out.contains("[fn (source-bound)] lower_bound$g$u64$e"),
        "expected concrete lower_bound$g$u64$e:\n{chk_out}"
    );
    assert!(
        chk_out.contains("[fn (source-bound)] lower_bound$g$u8$e"),
        "expected concrete lower_bound$g$u8$e:\n{chk_out}"
    );
    assert!(
        chk_out.contains("[fn (source-bound)] upper_bound(s: Slice<T>, target: T) -> usize"),
        "expected uninstantiated upper_bound template to remain source-bound:\n{chk_out}"
    );
    assert!(
        chk_out.contains("[fn (source-bound)] search_both"),
        "expected source-bound search_both:\n{chk_out}"
    );

    let stdout = build_and_run_native(&fl);
    // lower_bound([10,20,30,40], 25) = 2; lower_bound([1,5,9,15], 9) = 2 -> sum = 4
    assert_eq!(stdout.trim(), "4", "unexpected native stdout: {stdout}");
    let _ = std::fs::remove_dir_all(&tmp);
}

// ============================================================================
// Negative Tests (MUST fail in BOTH `flint` with F401 AND `flint-check-proof`)
// ============================================================================

#[test]
fn negative_generic_inc_u8_overflow_rejected_in_both_tools() {
    let tmp = tmp_dir("neg_u8_ovf");
    let fl = tmp.join("inc_u8_overflow.fl");
    std::fs::write(
        &fl,
        r#"
fn inc<T>(x: T) -> T
  requires x < 1000
  ensures result == x + 1
{
  x + 1
} proof {
  omega
}

fn call_u8(a: u8) -> u8 {
  inc(a)
}
"#,
    )
    .unwrap();

    // 1. Prover MUST fail with F401 on `inc$g$u8$e` (x = 255 < 1000 overflows u8!)
    let err = check_flint_rejects_f401(&fl);
    assert!(
        err.contains("must be true here: (x + 1) <= 255") && err.contains("it is false for: x = 255\n"),
        "expected F401 u8 overflow counterexample (`x = 255`), got:\n{err}"
    );

    // 2. Standalone checker MUST independently reject a forged trace for `inc$g$u8$e`!
    let forged = r#"{
  "format": "flint-proof-trace-v1",
  "source": "inc_u8_overflow.fl",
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
    let chk_err = check_standalone_rejects(&fl, forged);
    assert!(
        chk_err.contains("source-binding FAIL"),
        "expected source-binding FAIL in checker:\n{chk_err}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn negative_generic_f64_instantiation_rejected_in_both_tools() {
    let tmp = tmp_dir("neg_f64");
    let fl = tmp.join("generic_f64.fl");
    std::fs::write(
        &fl,
        r#"
fn id<T>(x: T) -> T
  ensures result == x
{
  x
} proof {
  omega
}

fn call_f64(x: f64) -> f64 {
  id(x)
}
"#,
    )
    .unwrap();

    // 1. Prover MUST reject `f64` with F401
    let err = check_flint_rejects_f401(&fl);
    assert!(
        err.contains("f64"),
        "expected F401 mentioning f64, got:\n{err}"
    );

    // 2. Standalone checker MUST reject `f64` independently
    let forged = r#"{
  "format": "flint-proof-trace-v1",
  "source": "generic_f64.fl",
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
    let chk_err = check_standalone_rejects(&fl, forged);
    assert!(
        chk_err.contains("source-binding FAIL") && chk_err.contains("f64"),
        "expected source-binding FAIL mentioning f64 in checker:\n{chk_err}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn negative_generic_false_ensures_on_signed_i64_rejected_in_both_tools() {
    let tmp = tmp_dir("neg_signed");
    let fl = tmp.join("generic_nonneg_i64.fl");
    std::fs::write(
        &fl,
        r#"
fn keep<T>(x: T) -> T
  ensures result >= 0
{
  x
} proof {
  omega
}

fn use_u64(a: u64) -> u64 { keep(a) }
fn use_i64(b: i64) -> i64 { keep(b) }
"#,
    )
    .unwrap();

    // `keep$g$u64$e` is true (u64 >= 0), but `keep$g$i64$e` is FALSE (i64 can be negative)!
    let err = check_flint_rejects_f401(&fl);
    assert!(
        err.contains("must be true here: x >= 0") && err.contains("it is false for: x = -1\n"),
        "expected F401 i64 negative counterexample, got:\n{err}"
    );

    let forged = r#"{
  "format": "flint-proof-trace-v1",
  "source": "generic_nonneg_i64.fl",
  "vcs": [
    {
      "kind": "fn",
      "item": "keep$g$u64$e",
      "obligation": "entry_and_postcondition",
      "arr_bounds": {},
      "hyps": [
        {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"0"}},
        {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"18446744073709551615"}}
      ],
      "goal": {"k":"T"},
      "proof": {"k":"true"}
    },
    {
      "kind": "fn",
      "item": "keep$g$i64$e",
      "obligation": "entry_and_postcondition",
      "arr_bounds": {},
      "hyps": [
        {"k":"ge","a":{"k":"var","n":"x"},"b":{"k":"int","v":"-9223372036854775808"}},
        {"k":"le","a":{"k":"var","n":"x"},"b":{"k":"int","v":"9223372036854775807"}}
      ],
      "goal": {"k":"T"},
      "proof": {"k":"true"}
    }
  ]
}"#;
    let chk_err = check_standalone_rejects(&fl, forged);
    assert!(
        chk_err.contains("source-binding FAIL"),
        "expected source-binding FAIL in checker for keep$g$i64$e:\n{chk_err}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn negative_forged_trace_dropping_instantiation_or_forging_type_bounds_rejected() {
    let tmp = tmp_dir("neg_forged_real");
    let fl = tmp.join("two_insts.fl");
    std::fs::write(
        &fl,
        r#"
fn add1_small<T>(x: T) -> T
  requires x < 100
  ensures result == x + 1
{
  x + 1
} proof {
  omega
}

fn call_both(a: u64, b: u8) -> u64
  requires a < 100
  requires b < 100
  ensures result == a + 1 + b + 1
{
  let r1 = add1_small(a)
  let r2 = add1_small(b)
  r1 + (r2 as u64)
} proof {
  omega
}
"#,
    )
    .unwrap();

    // First verify the real trace passes strict checking!
    let (valid_json, chk_out) = prove_and_strict_check(&fl);
    assert!(chk_out.contains("add1_small$g$u64$e"));
    assert!(chk_out.contains("add1_small$g$u8$e"));

    // Attack 1: Drop `add1_small$g$u8$e`'s VC from the real trace -> MUST be rejected!
    let marker = "\"item\":\"add1_small$g$u8$e\"";
    assert!(valid_json.contains(marker), "expected add1_small$g$u8$e in trace");
    // Locate the VC object containing add1_small$g$u8$e and remove it cleanly using a simple brace walk
    let pos = valid_json.find(marker).unwrap();
    let vc_start = valid_json[..pos].rfind("{\"kind\":\"fn\"").unwrap();
    let mut depth = 0usize;
    let mut vc_end = vc_start;
    for (idx, b) in valid_json.as_bytes()[vc_start..].iter().enumerate() {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    vc_end = vc_start + idx + 1;
                    break;
                }
            }
            _ => {}
        }
    }
    let dropped_json = if valid_json.as_bytes().get(vc_end) == Some(&b',') {
        format!("{}{}", &valid_json[..vc_start], &valid_json[vc_end + 1..])
    } else if vc_start > 0 && valid_json.as_bytes()[vc_start - 1] == b',' {
        format!("{}{}", &valid_json[..vc_start - 1], &valid_json[vc_end..])
    } else {
        panic!("could not splice VC object cleanly");
    };
    let err_drop = check_standalone_rejects(&fl, &dropped_json);
    assert!(
        err_drop.contains("source-binding FAIL") && err_drop.contains("add1_small$g$u8$e"),
        "expected dropped add1_small$g$u8$e rejection:\n{err_drop}"
    );

    // Attack 2: Forge `u64` domain bounds (`18446744073709551615`) on `add1_small$g$u8$e` (replace `255` inside its VC) -> MUST be rejected!
    let u8_vc_slice = &valid_json[vc_start..vc_end];
    assert!(
        u8_vc_slice.contains("\"255\""),
        "expected u8 upper bound 255 in add1_small$g$u8$e VC"
    );
    let forged_u8_vc = u8_vc_slice.replace("\"255\"", "\"18446744073709551615\"");
    let forged_bounds_json = format!(
        "{}{}{}",
        &valid_json[..vc_start],
        forged_u8_vc,
        &valid_json[vc_end..]
    );
    let err_bounds = check_standalone_rejects(&fl, &forged_bounds_json);
    assert!(
        err_bounds.contains("source-binding FAIL") && err_bounds.contains("add1_small$g$u8$e"),
        "expected forged u64 bounds on add1_small$g$u8$e rejection:\n{err_bounds}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

// ============================================================================
// Unused Generic Proven Functions
// ============================================================================

#[test]
fn positive_unused_generic_proven_functions_verify_parametrically_and_strict_check() {
    let tmp = tmp_dir("pos_unused_generic");
    let fl = tmp.join("unused_generics.fl");
    std::fs::write(
        &fl,
        r#"
fn id<T>(x: T) -> T
  ensures result == x
{
  x
} proof {
  omega
}

fn id_stmt<T>(x: T) -> T
  ensures result == x
{
  let y = x
  y
} proof {
  omega
}

fn id_ret<T>(x: T) -> T
  ensures result == x
{
  return x
} proof {
  omega
}

fn first_elem<T>(xs: Slice<T>) -> T
  requires xs.len > 0
  ensures result == xs[0]
{
  xs[0]
} proof {
  omega
}

fn pick<T>(b: bool, x: T, y: T) -> T
  ensures (b => result == x) && (!b => result == y)
{
  if b {
    x
  } else {
    y
  }
} proof {
  omega
}

fn pick_match<T>(k: u64, x: T, y: T) -> T
  ensures (k == 0 => result == x) && (k != 0 => result == y)
{
  match k {
    0 => x,
    _ => y,
  }
} proof {
  omega
}

fn first_pair<A, B>(a: A, _b: B) -> A
  ensures result == a
{
  a
} proof {
  omega
}

fn swap_t<T>(inout a: T, inout b: T)
  ensures a == old(b) && b == old(a)
{
  let tmp: T = a
  a = b
  b = tmp
} proof {
  omega
}

fn mk_buf<T>() -> Buf<T> with { Alloc }
  ensures result.len == 0
{
  Buf<T>::new()
} proof {
  omega
}

fn id_buf<T>(b: Buf<T>) -> Buf<T>
  ensures result.len == b.len
{
  b
} proof {
  omega
}

fn push_one<T>(inout b: Buf<T>, x: T) with { Alloc }
  requires b.len < 100
  ensures b.len == old(b).len + 1
{
  b.push(x)
} proof {
  omega
}

fn pop_one<T>(inout b: Buf<T>) -> T
  requires b.len > 0
  ensures b.len + 1 == old(b).len
{
  b.pop()
} proof {
  omega
}

fn push_n<T>(inout b: Buf<T>, x: T, n: usize) with { Alloc }
  requires b.len + n <= 1000
  ensures b.len == old(b).len + n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    invariant b.len == old(b).len + i
    decreases n - i
  {
    b.push(x)
    i = i + 1
  }
} proof {
  omega
}

fn len_plus_one<T>(xs: Slice<T>) -> usize
  requires xs.len < 100
  ensures result == xs.len + 1
{
  xs.len + 1
} proof {
  omega
}

fn id_twice<U>(x: U) -> U
  ensures result == x
{
  id(id(x))
} proof {
  omega
}

// `used_id` is called concretely in `main` AND called polymorphically by unused `unused_wrapper`.
fn used_id<T>(x: T) -> T
  ensures result == x
{
  x
} proof {
  omega
}

fn unused_wrapper<T>(x: T) -> T
  ensures result == x
{
  used_id(x)
} proof {
  omega
}

fn main() with { Fs } {
  let v = used_id(42 as u64)
  Fs.print_u64(v)
}
"#,
    )
    .unwrap();

    // 1. Both `flint explain --proof --strict-termination` and standalone `flint-check-proof --source --strict-termination` pass.
    let (_json, chk_out) = prove_and_strict_check(&fl);
    for expected in [
        "[fn (source-bound)] id(x: T) -> T",
        "[fn (source-bound)] id_stmt(x: T) -> T",
        "[fn (source-bound)] id_ret(x: T) -> T",
        "[fn (source-bound)] first_elem(xs: Slice<T>) -> T",
        "[fn (source-bound)] pick(b: bool, x: T, y: T) -> T",
        "[fn (source-bound)] pick_match(k: u64, x: T, y: T) -> T",
        "[fn (source-bound)] first_pair(a: A, _b: B) -> A",
        "[fn (source-bound)] swap_t(inout a: T, inout b: T) -> void",
        "[fn (source-bound)] mk_buf() -> Buf<T>",
        "[fn (source-bound)] id_buf(b: Buf<T>) -> Buf<T>",
        "[fn (source-bound)] push_one(inout b: Buf<T>, x: T) -> void",
        "[fn (source-bound)] pop_one(inout b: Buf<T>) -> T",
        "[fn (source-bound)] push_n(inout b: Buf<T>, x: T, n: usize) -> void",
        "[fn (source-bound)] len_plus_one(xs: Slice<T>) -> usize",
        "[fn (source-bound)] id_twice(x: U) -> U",
        "[fn (source-bound)] used_id$g$u64$e(x: u64) -> u64",
        "[fn (source-bound)] used_id(x: T) -> T",
        "[fn (source-bound)] unused_wrapper(x: T) -> T",
    ] {
        assert!(
            chk_out.contains(expected),
            "expected `{expected}` in strict checker output:\n{chk_out}"
        );
    }

    // 2. `flint check --no-cache` passes too.
    let chk = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", "--no-cache", fl.to_str().unwrap()])
        .output()
        .expect("spawn flint check");
    assert!(
        chk.status.success(),
        "flint check --no-cache failed on unused generics:\n{}\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );

    // 3. Native build & run still works cleanly (`verify_compiled_generic_coverage` satisfied).
    let stdout = build_and_run_native(&fl);
    assert_eq!(stdout.trim(), "42");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn negative_unused_generic_proven_functions_reject_cleanly_never_unsupported_expr_stmt() {
    let tmp = tmp_dir("neg_unused_generic");

    let forged_trace = r#"{
  "format": "flint-proof-trace-v1",
  "source": "neg.fl",
  "vcs": [{
    "kind": "fn",
    "item": "bad",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#;

    let cases: &[(&str, &str, &str)] = &[
        (
            "arith_add",
            "fn bad<T>(x: T) -> T requires x < 100 ensures result == x + 1 { x + 1 } proof { omega }\nfn main() {}\n",
            "cannot determine integer width",
        ),
        (
            "cmp_lt",
            "fn bad<T>(x: T, y: T) -> T ensures result >= x && result >= y { if x < y { y } else { x } } proof { omega }\nfn main() {}\n",
            "cannot determine integer width",
        ),
        (
            "unary_neg",
            "fn bad<T>(x: T) -> T ensures result == -x { -x } proof { omega }\nfn main() {}\n",
            "cannot determine integer width",
        ),
        (
            "ret_slice",
            "fn bad<T>(s: Slice<T>) -> Slice<T> ensures result.len == s.len { s } proof { omega }\nfn main() {}\n",
            "unsupported return type",
        ),
        (
            "false_id",
            "fn bad<T>(x: T, y: T) -> T ensures result == y { x } proof { omega }\nfn main() {}\n",
            "verification condition `entry_and_postcondition` failed",
        ),
        (
            "false_nonneg",
            "fn bad<T>(x: T) -> T ensures result >= 0 { x } proof { omega }\nfn main() {}\n",
            "verification condition `entry_and_postcondition` failed",
        ),
        (
            "false_oob",
            "fn bad<T>(xs: Slice<T>) -> T ensures result == xs[0] { xs[0] } proof { omega }\nfn main() {}\n",
            "verification condition `entry_and_postcondition` failed",
        ),
    ];

    for &(tag, src, expected_msg) in cases {
        let fl = tmp.join(format!("{tag}.fl"));
        std::fs::write(&fl, src).unwrap();

        let err = check_flint_rejects_f401(&fl);
        assert!(
            !err.contains("unsupported expression statement"),
            "[{tag}] must NEVER emit confusing 'unsupported expression statement':\n{err}"
        );
        assert!(
            err.contains(expected_msg),
            "[{tag}] expected `{expected_msg}` in flint explain F401, got:\n{err}"
        );

        let chk = Command::new(flint_bin())
            .current_dir(workspace_root())
            .args(["check", "--no-cache", fl.to_str().unwrap()])
            .output()
            .expect("spawn flint check");
        let chk_comb = format!(
            "{}{}",
            String::from_utf8_lossy(&chk.stdout),
            String::from_utf8_lossy(&chk.stderr)
        );
        assert!(
            !chk.status.success() && chk_comb.contains("F401"),
            "[{tag}] flint check MUST reject with F401, got:\n{chk_comb}"
        );
        assert!(
            !chk_comb.contains("unsupported expression statement"),
            "[{tag}] flint check must NEVER emit 'unsupported expression statement':\n{chk_comb}"
        );

        let standalone_err = check_standalone_rejects(&fl, forged_trace);
        assert!(
            !standalone_err.contains("unsupported expression statement"),
            "[{tag}] standalone checker must NEVER emit 'unsupported expression statement':\n{standalone_err}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
