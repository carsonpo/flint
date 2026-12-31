//! Regression suite for the 4+ audit findings on `567e4d9`:
//! - Fix 1: `RangeProd` array-write soundness (3 false claims, real crash reproducer with
//!   `st_verify_shape_product`, false `RangeCount` & `RangeProd` claims after write / push /
//!   pop+push / loop / `inout` call, plus TRUE write-outside-range claim proved & checked strictly).

mod common;
use common::X86_HOST;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

/// Ensures timing-sensitive performance regression tests run alone inside this binary.
static TIMING_ISOLATION: RwLock<()> = RwLock::new(());

fn timing_solo_guard() -> RwLockWriteGuard<'static, ()> {
    TIMING_ISOLATION.write().unwrap_or_else(|e| e.into_inner())
}

fn non_timing_guard() -> RwLockReadGuard<'static, ()> {
    TIMING_ISOLATION.read().unwrap_or_else(|e| e.into_inner())
}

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
    assert!(p.exists(), "flint-check-proof binary missing at `{}`", p.display());
    p
}

fn tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "flint_audit_567e4d9_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn assert_flint_rejects_f401(fl_path: &Path, cwd: &Path, tag: &str) {
    let out = Command::new(flint_bin())
        .current_dir(cwd)
        .args(["check", "--no-cache", "--strict-termination", fl_path.to_str().unwrap()])
        .output()
        .expect("spawn flint check");
    let comb = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success() && comb.contains("F401") && !comb.contains("unsupported body"),
        "[{tag}] expected F401 proof rejection from flint (not malformed spec), got status={:?}:\n{comb}",
        out.status.code()
    );
}

#[test]
fn fix1_range_prod_and_count_soundness_all_false_claims_rejected_and_true_outside_write_proved() {
    let _shared = non_timing_guard();
    let dir = tmp_dir("fix1_range_prod");
    let root = workspace_root();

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

    let false_cases: &[(&str, &str)] = &[
        // 1. Exact audit reproducer: `b[0] = x` with `slice_prod(b, 0, 1) == 1`
        (
            "rp_write_in_range_const",
            r#"
fn f(inout b: Buf<u64>, x: u64)
  requires b.len == 1 && slice_prod(b, 0, 1) == 1
  ensures b.len == 1 && slice_prod(b, 0, 1) == 1
{ b[0] = x } proof { omega }
fn main() with { Fs } { Fs.print_u64(1) }
"#,
        ),
        // 2. False `slice_prod(b, 0, b.len) == slice_prod(old(b), 0, b.len)` after `b[i] = x`
        (
            "rp_write_preserves_old_full",
            r#"
fn f(inout b: Buf<u64>, i: usize, x: u64)
  requires i < b.len
  ensures slice_prod(b, 0, b.len) == slice_prod(old(b), 0, b.len)
{ b[i] = x } proof { omega }
"#,
        ),
        // 3. Same claim through a struct field: `linear struct S { b: Buf<u64> }, s.b[0] = x`
        (
            "rp_struct_field_write",
            r#"
linear struct S { b: Buf<u64> }
fn f(inout s: S, x: u64)
  requires s.b.len == 1 && slice_prod(s.b, 0, 1) == 1
  ensures s.b.len == 1 && slice_prod(s.b, 0, 1) == 1
{ s.b[0] = x } proof { omega }
"#,
        ),
        // 4. RangeProd after push
        (
            "rp_push",
            r#"
fn f(inout b: Buf<u64>, x: u64) with { Alloc }
  requires b.len == 1 && slice_prod(b, 0, 1) == 1
  ensures slice_prod(b, 0, b.len) == 1
{ b.push(x) } proof { omega }
"#,
        ),
        // 5. RangeProd after pop + push
        (
            "rp_pop_then_push",
            r#"
fn f(inout b: Buf<u64>, x: u64) with { Alloc }
  requires b.len == 1 && slice_prod(b, 0, 1) == 1
  ensures b.len == 1 && slice_prod(b, 0, 1) == 1
{ let _ = b.pop(); b.push(x) } proof { omega }
"#,
        ),
        // 6. RangeProd after loop write
        (
            "rp_loop_write",
            r#"
fn f(inout b: Buf<u64>, x: u64)
  requires b.len == 1 && slice_prod(b, 0, 1) == 1
  ensures b.len == 1 && slice_prod(b, 0, 1) == 1
{
  let mut k: usize = 0
  while k < 1
    invariant k <= 1 && b.len == 1
    decreases 1 - k
  {
    b[0] = x
    k = k + 1
  }
} proof { omega }
"#,
        ),
        // 7. RangeProd after inout call
        (
            "rp_inout_call",
            r#"
fn clobber(inout b: Buf<u64>, x: u64)
  requires b.len == 1
  ensures b.len == 1
{ b[0] = x } proof { omega }
fn f(inout b: Buf<u64>, x: u64)
  requires b.len == 1 && slice_prod(b, 0, 1) == 1
  ensures b.len == 1 && slice_prod(b, 0, 1) == 1
{ clobber(inout b, x) } proof { omega }
"#,
        ),
        // 8. RangeCount after write
        (
            "rc_write_in_range",
            r#"
fn f(inout b: Buf<u64>, x: u64)
  requires b.len == 1 && slice_count(b, 7) == 1
  ensures b.len == 1 && slice_count(b, 7) == 1
{ b[0] = x } proof { omega }
"#,
        ),
        // 9. RangeCount after push
        (
            "rc_push",
            r#"
fn f(inout b: Buf<u64>, x: u64) with { Alloc }
  requires b.len == 1 && slice_count(b, 7) == 0
  ensures slice_count(b, 7) == 0
{ b.push(x) } proof { omega }
"#,
        ),
        // 10. RangeCount after pop + push
        (
            "rc_pop_then_push",
            r#"
fn f(inout b: Buf<u64>, x: u64) with { Alloc }
  requires b.len == 1 && slice_count(b, 7) == 1
  ensures b.len == 1 && slice_count(b, 7) == 1
{ let _ = b.pop(); b.push(x) } proof { omega }
"#,
        ),
        // 11. RangeCount after loop write
        (
            "rc_loop_write",
            r#"
fn f(inout b: Buf<u64>, x: u64)
  requires b.len == 1 && slice_count(b, 7) == 1
  ensures b.len == 1 && slice_count(b, 7) == 1
{
  let mut k: usize = 0
  while k < 1
    invariant k <= 1 && b.len == 1
    decreases 1 - k
  {
    b[0] = x
    k = k + 1
  }
} proof { omega }
"#,
        ),
        // 12. RangeCount after inout call
        (
            "rc_inout_call",
            r#"
fn clobber(inout b: Buf<u64>, x: u64)
  requires b.len == 1
  ensures b.len == 1
{ b[0] = x } proof { omega }
fn f(inout b: Buf<u64>, x: u64)
  requires b.len == 1 && slice_count(b, 7) == 1
  ensures b.len == 1 && slice_count(b, 7) == 1
{ clobber(inout b, x) } proof { omega }
"#,
        ),
    ];

    std::thread::scope(|s| {
        for &(tag, body) in false_cases {
            let dir_ref = &dir;
            let root_ref = &root;
            s.spawn(move || {
                let fl = dir_ref.join(format!("{tag}.fl"));
                std::fs::write(&fl, format!("{spec_defs}\n{body}")).unwrap();
                assert_flint_rejects_f401(&fl, root_ref, tag);
            });
        }
    });

    // Exact real-crash reproducer from the audit (uses a copy of `packages/verified_weights/proofs.fl`
    // named `wproofs.fl` in the same directory).
    let wproofs_src = std::fs::read_to_string(root.join("packages/verified_weights/proofs.fl"))
        .expect("read verified_weights/proofs.fl");
    std::fs::write(dir.join("wproofs.fl"), wproofs_src).unwrap();
    let crash_fl = dir.join("crash_repro.fl");
    std::fs::write(
        &crash_fl,
        r#"use "wproofs.fl"
fn put(inout b: Buf<u64>, x: u64)
  requires b.len == 1 && slice_prod(b, 0, 1) == 1
  ensures b.len == 1 && slice_prod(b, 0, 1) == 1
{ b[0] = x } proof { omega }
fn rd(inout b: Buf<u64>, a: Slice<u64>, x: u64) -> u64
  requires b.len == 1 && a.len == 2
  ensures result == 0 || result == a[1]
{
  let r0 = st_verify_shape_product(b.as_slice(), 0, 1, 8, 1, 1)
  if r0 != 1 { return 0 }
  put(inout b, x)
  let r1 = st_verify_shape_product(b.as_slice(), 0, 1, 8, x, x)
  if r1 != 1 { return 0 }
  let i = x as usize
  a[i]
} proof { omega }
fn main() with { Alloc, Fs } {
  let mut b = Buf<u64>::new()
  b.push(1)
  let mut a = Buf<u64>::new()
  a.push(10)
  a.push(20)
  Fs.print_u64(rd(inout b, a.as_slice(), 100000000000))
  a.free()
  b.free()
}
"#,
    )
    .unwrap();
    assert_flint_rejects_f401(&crash_fl, &dir, "real_crash_repro");

    // TRUE claim: writing OUTSIDE `[lo, hi)` MUST still preserve `slice_prod(b, lo, hi)`
    // in BOTH `flint explain --proof --strict-termination --emit-proof-trace` AND strict `flint-check-proof`!
    let true_fl = dir.join("rp_write_outside_ok.fl");
    let true_tr = dir.join("rp_write_outside_ok.json");
    std::fs::write(
        &true_fl,
        format!(
            r#"{spec_defs}
fn write_outside_const(inout b: Buf<u64>, x: u64)
  requires b.len >= 3 && slice_prod(b, 0, 2) == 6
  ensures b.len == old(b).len && slice_prod(b, 0, 2) == 6
{{
  b[2] = x
}} proof {{ omega }}

fn write_outside_sym(inout b: Buf<u64>, lo: usize, hi: usize, idx: usize, x: u64)
  requires lo <= hi && hi <= idx && idx < b.len
  ensures b.len == old(b).len && slice_prod(b, lo, hi) == slice_prod(old(b), lo, hi)
{{
  b[idx] = x
}} proof {{ omega }}
"#
        ),
    )
    .unwrap();
    let exp = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "explain",
            "--proof",
            "--strict-termination",
            "--emit-proof-trace",
            true_tr.to_str().unwrap(),
            true_fl.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain on true write_outside");
    assert!(
        exp.status.success(),
        "TRUE write-outside-range RangeProd claim failed to prove:\n{}\n{}",
        String::from_utf8_lossy(&exp.stdout),
        String::from_utf8_lossy(&exp.stderr)
    );
    let chk = Command::new(check_proof_bin())
        .args([
            "--source",
            true_fl.to_str().unwrap(),
            "--strict-termination",
            true_tr.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof on true write_outside");
    assert!(
        chk.status.success(),
        "TRUE write-outside-range RangeProd claim rejected by strict flint-check-proof:\n{}\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fix2_cache_digest_build_edit_build_rejects_struct_and_enum_collisions() {
    let _shared = non_timing_guard();
    let dir = tmp_dir("fix2_cache_digest");
    let src_fl = dir.join("prog.fl");
    let out_bin = dir.join("prog_bin");

    // 1. Struct collision build-edit-build reproducer (with proof cache ON!):
    //    Before Fix 2, `{ a: A, bc: u8 }` and `{ a: Ab, c: u8 }` hashed to the same
    //    `prog_ctx_digest`, so the second build reused the cached `.ok` marker and compiled
    //    a binary that violated `ensures result <= 9` (printing 77)!
    let valid_struct_prog = r#"
struct A { v: u8 }
struct Ab { v: u64 }
struct S { x: u64, a: A, bc: u8 }
fn f(s: S) -> u64
  ensures result <= 255
{ s.a.v as u64 } proof { omega }
fn main() with { Fs } {
  let s = S { x: 0, a: A { v: 7 }, bc: 1 }
  Fs.print_u64(f(s))
}
"#;
    let invalid_struct_prog = r#"
struct A { v: u8 }
struct Ab { v: u64 }
struct S { x: u64, a: Ab, c: u8 }
fn f(s: S) -> u64
  ensures result <= 255
{ s.a.v as u64 } proof { omega }
fn main() with { Fs } {
  let s = S { x: 0, a: Ab { v: 777 }, c: 1 }
  Fs.print_u64(f(s))
}
"#;

    std::fs::write(&src_fl, valid_struct_prog).unwrap();
    let b1 = Command::new(flint_bin())
        .current_dir(&dir)
        .args(["build", src_fl.to_str().unwrap(), "-o", out_bin.to_str().unwrap()])
        .output()
        .expect("first build (valid struct)");
    assert!(
        b1.status.success(),
        "first build (valid struct) should succeed:\n{}{}",
        String::from_utf8_lossy(&b1.stdout),
        String::from_utf8_lossy(&b1.stderr)
    );

    // Edit struct in place with cache STILL ENABLED!
    std::fs::write(&src_fl, invalid_struct_prog).unwrap();
    let b2 = Command::new(flint_bin())
        .current_dir(&dir)
        .args(["build", src_fl.to_str().unwrap(), "-o", out_bin.to_str().unwrap()])
        .output()
        .expect("second build (colliding struct edit)");
    let comb2 = format!(
        "{}\n{}",
        String::from_utf8_lossy(&b2.stdout),
        String::from_utf8_lossy(&b2.stderr)
    );
    assert!(
        !b2.status.success() && comb2.contains("F401"),
        "second build after struct edit MUST reject with F401 (cache must NOT collide!):\n{comb2}"
    );

    // 2. Enum variant name & payload collision build-edit-build reproducer (with proof cache ON!):
    let enum_fl = dir.join("enum_prog.fl");
    let enum_bin = dir.join("enum_bin");
    let valid_enum_prog = r#"
enum E { K(u8), Xyz(u64) }
fn f(e: E) -> u64
  ensures result <= 255
{
  match e {
    E::K(v) => v as u64,
    E::Xyz(_) => 0,
  }
} proof { omega }
fn main() with { Fs } {
  Fs.print_u64(f(E::K(9 as u8)))
}
"#;
    let invalid_enum_prog = r#"
enum E { K(u64), Xyz(u8) }
fn f(e: E) -> u64
  ensures result <= 255
{
  match e {
    E::K(v) => v as u64,
    E::Xyz(_) => 0,
  }
} proof { omega }
fn main() with { Fs } {
  Fs.print_u64(f(E::K(999)))
}
"#;

    std::fs::write(&enum_fl, valid_enum_prog).unwrap();
    let eb1 = Command::new(flint_bin())
        .current_dir(&dir)
        .args(["build", enum_fl.to_str().unwrap(), "-o", enum_bin.to_str().unwrap()])
        .output()
        .expect("first build (valid enum)");
    assert!(
        eb1.status.success(),
        "first build (valid enum) should succeed:\n{}{}",
        String::from_utf8_lossy(&eb1.stdout),
        String::from_utf8_lossy(&eb1.stderr)
    );

    std::fs::write(&enum_fl, invalid_enum_prog).unwrap();
    let eb2 = Command::new(flint_bin())
        .current_dir(&dir)
        .args(["build", enum_fl.to_str().unwrap(), "-o", enum_bin.to_str().unwrap()])
        .output()
        .expect("second build (edited enum payload)");
    let ecomb2 = format!(
        "{}\n{}",
        String::from_utf8_lossy(&eb2.stdout),
        String::from_utf8_lossy(&eb2.stderr)
    );
    assert!(
        !eb2.status.success() && ecomb2.contains("F401"),
        "second build after enum edit MUST reject with F401 (cache must NOT collide!):\n{ecomb2}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fix3_unknown_or_misspelled_fn_in_contract_rejected_in_every_position() {
    let _shared = non_timing_guard();
    let dir = tmp_dir("fix3_unknown_spec");
    let root = workspace_root();

    // Every contract / specification position MUST reject an unresolved call `whatever(...)`
    // with `F401`, `"unknown function"`, and a source location (`-->`).
    let cases: &[(&str, &str)] = &[
        (
            "in_requires_verified",
            r#"
fn f(b: Slice<u64>) -> u64
  requires whatever(b, 0, 1) == 1
  ensures result == 1
{ 1 } proof { omega }
"#,
        ),
        (
            "in_requires_unverified",
            r#"
fn f(b: Slice<u64>) -> u64
  requires whatever(b, 0, 1) == 1
{ 1 }
"#,
        ),
        (
            "in_ensures_verified",
            r#"
fn f(b: Slice<u64>) -> u64
  ensures result == whatever(b, 0, 1)
{ 1 } proof { omega }
"#,
        ),
        (
            "in_ensures_bool_pos",
            r#"
fn f(b: Slice<u64>) -> u64
  ensures whatever(b, 0, 1)
{ 1 } proof { omega }
"#,
        ),
        (
            "in_while_invariant",
            r#"
fn f(b: Slice<u64>, n: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n && whatever(b, 0, 1) == 1
    decreases n - i
  {
    i = i + 1
  }
  i
} proof { omega }
"#,
        ),
        (
            "in_for_invariant",
            r#"
fn f(b: Slice<u64>, n: usize) -> usize
  ensures result == n
{
  let mut s: usize = 0
  for i in 0..n
    invariant s == i && whatever(b, 0, 1) == 1
  {
    s = s + 1
  }
  s
} proof { omega }
"#,
        ),
        (
            "in_while_decreases",
            r#"
fn f(b: Slice<u64>, n: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases whatever(b, i, n)
  {
    i = i + 1
  }
  i
} proof { omega }
"#,
        ),
        (
            "in_fn_decreases",
            r#"
fn f(b: Slice<u64>, n: usize) -> usize
  decreases whatever(b, 0, n)
  ensures result == 0
{
  if n == 0 { 0 } else { f(b, n - 1) }
} proof { omega }
"#,
        ),
        (
            "in_assert_stmt",
            r#"
fn f(b: Slice<u64>) -> u64
  ensures result == 1
{
  assert whatever(b, 0, 1) == whatever(b, 0, 1)
  1
} proof { omega }
"#,
        ),
        (
            "in_lemma_ensures",
            r#"
lemma l(b: Slice<u64>)
  ensures whatever(b, 0, 1) == whatever(b, 0, 1)
{ omega }
"#,
        ),
        (
            "in_lemma_body_assert",
            r#"
lemma l(b: Slice<u64>)
  ensures b.len >= 0
{
  assert whatever(b, 0, 1) == whatever(b, 0, 1);
  omega
}
"#,
        ),
        (
            "in_theorem_requires",
            r#"
theorem t(b: Slice<u64>)
  requires whatever(b, 0, 1) == 1
  ensures b.len >= 0
{ omega }
"#,
        ),
        (
            "in_theorem_ensures",
            r#"
theorem t(b: Slice<u64>)
  ensures whatever(b, 0, 1) == whatever(b, 0, 1)
{ omega }
"#,
        ),
        (
            "in_theorem_body_assert",
            r#"
theorem t(b: Slice<u64>)
  ensures b.len >= 0
{
  assert whatever(b, 0, 1) == whatever(b, 0, 1);
  omega
}
"#,
        ),
        (
            "in_theorem_body_by_cases",
            r#"
theorem t(b: Slice<u64>)
  ensures b.len >= 0
{
  by_cases whatever(b, 0, 1) == 1 { omega } else { omega }
}
"#,
        ),
        (
            "in_spec_fn_body",
            r#"
spec fn s(b: Slice<u64>) -> u64 {
  whatever(b, 0, 1)
}
fn f(b: Slice<u64>) -> u64
  ensures result == 1
{ 1 } proof { omega }
"#,
        ),
        (
            "in_spec_fn_requires",
            r#"
spec fn s(b: Slice<u64>, x: u64) -> u64
  requires whatever(b, 0, 1) == 1
{ x }
fn f(b: Slice<u64>) -> u64
  ensures result == 1
{ 1 } proof { omega }
"#,
        ),
        (
            "in_spec_fn_ensures",
            r#"
spec fn s(b: Slice<u64>, x: u64) -> u64
  ensures result == whatever(b, 0, 1)
{ x }
fn f(b: Slice<u64>) -> u64
  ensures result == 1
{ 1 } proof { omega }
"#,
        ),
    ];

    std::thread::scope(|s| {
        for &(tag, src) in cases {
            let dir_ref = &dir;
            let root_ref = &root;
            s.spawn(move || {
                let fl = dir_ref.join(format!("{tag}.fl"));
                std::fs::write(&fl, src).unwrap();
                let out = Command::new(flint_bin())
                    .current_dir(root_ref)
                    .args(["check", "--no-cache", fl.to_str().unwrap()])
                    .output()
                    .expect("spawn flint check");
                let comb = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                let ok_code = if tag == "in_spec_fn_body" {
                    comb.contains("F202") || comb.contains("F401")
                } else {
                    comb.contains("F401")
                };
                let ok_msg = comb.contains("unknown function")
                    || (tag.starts_with("in_spec_fn_") && comb.contains("unsupported call to non-spec function"));
                assert!(
                    !out.status.success() && ok_code && ok_msg && comb.contains("-->"),
                    "[{tag}] expected F401/F202 'unknown function' with source span, got status={:?}:\n{comb}",
                    out.status.code()
                );
            });
        }
    });

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fix6_req_sat_quantified_and_nonlinear_theorems_stay_fast() {
    let _solo = timing_solo_guard();
    let dir = tmp_dir("fix6_req_sat_perf");
    let root = workspace_root();

    // Generate 16 valid quantified theorems with multiple nested `forall` + implication +
    // nonlinear `requires` clauses (modeled on `fact_masks.fl`, which took 17.8s on 567e4d9
    // when `req_sat` ran a 48-branch `omega` refutation on every theorem!).
    let mut src = String::new();
    for i in 0..16 {
        src.push_str(&format!(
            r#"
theorem q_thm_{i}(a: Slice<u64>, b: Slice<u64>, mask: Slice<u64>, n: usize, k: usize)
  requires n >= 1 && n <= 1000 && a.len == n && b.len == n && mask.len == n && k <= n
  requires forall j in 0..n: (mask[j] <= 2 && ((mask[j] == 0) => (a[j] == 0)) && ((mask[j] == 1) => (a[j] == b[j])) && ((mask[j] == 2) => (a[j] <= b[j] + 1)))
  requires forall j in 0..k: (mask[j] == 1 && b[j] <= 1000000 && (a[j] * b[j] <= 1000000000000))
  requires forall p in 0..k: forall q in p + 1..k: (a[p] != a[q] || b[p] == b[q])
  ensures forall j in 0..k: (a[j] == b[j])
{{ intro j; omega }}
"#
        ));
    }
    let fl = dir.join("quant_theorems.fl");
    std::fs::write(&fl, &src).unwrap();

    let t0 = std::time::Instant::now();
    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args(["check", "--no-cache", fl.to_str().unwrap()])
        .output()
        .expect("spawn flint check on quant_theorems.fl");
    let elapsed = t0.elapsed();
    assert!(
        out.status.success(),
        "quant_theorems.fl failed to check:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        elapsed.as_secs_f64() < 3.0,
        "req_sat quantified performance regression: 16 quantified theorems took {:.2}s (budget < 3.0s)",
        elapsed.as_secs_f64()
    );
    println!(
        "[fix6] 16 quantified/nonlinear theorems checked in {:.3}s",
        elapsed.as_secs_f64()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

fn hub_is_reachable() -> bool {
    Command::new("ssh")
        .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
        .output()
        .is_ok_and(|o| o.status.success())
}

fn run_x64_live_if_available(elf_path: &Path, tag: &str) -> Option<String> {
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let out = Command::new(elf_path).output().expect("run x86-64 ELF natively");
        assert!(
            out.status.success(),
            "[{tag}] native x86-64 execution failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        return Some(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    if hub_is_reachable() {
        let remote = format!("/tmp/flint_audit567_{}_{tag}.elf", std::process::id());
        let cp = Command::new("scp")
            .args(["-q", elf_path.to_str().unwrap(), &format!("{X86_HOST}:{remote}")])
            .output()
            .expect("scp to the x86-64 host");
        assert!(cp.status.success(), "[{tag}] scp to the x86-64 host failed");
        let run = Command::new("ssh")
            .args([X86_HOST, &format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc")])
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
    None
}

#[test]
fn fix5_arm64_and_x86_64_stack_params_14_15_16_20_30_and_ring_parity() {
    let _shared = non_timing_guard();
    let dir = tmp_dir("fix5_stack_params");
    let root = workspace_root();

    // Comprehensive ABI stress test:
    // - 14, 15, 16, 20, and 30 GPR parameters (leaf, nested calls, callee-saved preservation)
    // - Mixed integers, slices (2 GPRs each), inout Bufs (3 GPRs each), and >8 FP parameters (12 f64s)
    // - Deep recursion with 16 parameters + callee-saved locals surviving across recursive calls
    let stress_src = r#"
fn sum14(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64,
  a7: u64, a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64
) -> u64 {
  a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9 + a9*10 + a10*11 + a11*12 + a12*13 + a13*14
}

fn sum15(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64,
  a7: u64, a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64,
  a14: u64
) -> u64 {
  sum14(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13) + a14 * 15
}

fn sum16_rec(
  depth: u64,
  a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64,
  a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64, a14: u64, a15: u64
) -> u64 {
  let keep0 = a14 * 3 + a15 * 7
  let keep1 = a12 + a13 * 5 + depth * 11
  if depth == 0 {
    return a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 * 17 + a15 * 19
  }
  let sub = sum16_rec(
    depth - 1,
    a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a1 + depth
  )
  sub + keep0 + keep1
}

fn mix20_slices_bufs(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64,
  s1: Slice<u64>, s2: Slice<u64>,
  a5: u64, a6: u64, a7: u64, a8: u64, a9: u64,
  inout b1: Buf<u64>, inout b2: Buf<u64>,
  a10: u64, a11: u64
) -> u64 with { Alloc } {
  // 5 + 2 + 2 + 5 + 3 + 3 + 2 = 22 GPR params (plus nested call to sum15)!
  let base = sum15(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, s1.len as u64, s2.len as u64, b1.len as u64)
  let mut acc = base
  if s1.len > 1 { acc = acc + s1[0] * 3 + s1[1] * 5 }
  if s2.len > 1 { acc = acc + s2[0] * 7 + s2[1] * 11 }
  b1.push(a10 + a11)
  b2.push(acc)
  acc + (b1.len as u64) * 13 + (b2.len as u64) * 17
}

fn sum30_nested(
  p0: u64, p1: u64, p2: u64, p3: u64, p4: u64, p5: u64, p6: u64, p7: u64, p8: u64, p9: u64,
  p10: u64, p11: u64, p12: u64, p13: u64, p14: u64, p15: u64, p16: u64, p17: u64, p18: u64, p19: u64,
  p20: u64, p21: u64, p22: u64, p23: u64, p24: u64, p25: u64, p26: u64, p27: u64, p28: u64, p29: u64
) -> u64 {
  let c0 = p0 + p14 * 2 + p29 * 3
  let c1 = p15 * 5 + p28 * 7
  let part1 = sum15(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14)
  let part2 = sum15(p15, p16, p17, p18, p19, p20, p21, p22, p23, p24, p25, p26, p27, p28, p29)
  part1 + part2 * 2 + c0 + c1
}

fn sum12_fp_and_16_gpr(
  g0: u64, g1: u64, g2: u64, g3: u64, g4: u64, g5: u64, g6: u64, g7: u64,
  f0: f64, f1: f64, f2: f64, f3: f64, f4: f64, f5: f64, f6: f64, f7: f64,
  f8: f64, f9: f64, f10: f64, f11: f64,
  g8: u64, g9: u64, g10: u64, g11: u64, g12: u64, g13: u64, g14: u64, g15: u64
) -> u64 {
  let fsum = f0 + f1*2.0 + f2*3.0 + f3*4.0 + f4*5.0 + f5*6.0 + f6*7.0 + f7*8.0 + f8*9.0 + f9*10.0 + f10*11.0 + f11*12.0
  let gsum = g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7 + g8 + g9 + g10 + g11 + g12 + g13 + g14 * 29 + g15 * 31
  gsum + (fsum as u64)
}

fn main() with { Alloc, Fs } {
  let r14 = sum14(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
  let r15 = sum15(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
  let r16 = sum16_rec(6, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
  let mut s1 = Buf<u64>::new()
  s1.push(101)
  s1.push(202)
  let mut s2 = Buf<u64>::new()
  s2.push(303)
  s2.push(404)
  let mut b1 = Buf<u64>::new()
  b1.push(11)
  let mut b2 = Buf<u64>::new()
  b2.push(22)
  let r20 = mix20_slices_bufs(
    1, 2, 3, 4, 5,
    s1.as_slice(), s2.as_slice(),
    6, 7, 8, 9, 10,
    inout b1, inout b2,
    77, 88
  )
  let r30 = sum30_nested(
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30
  )
  let rfp = sum12_fp_and_16_gpr(
    1, 2, 3, 4, 5, 6, 7, 8,
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    9, 10, 11, 12, 13, 14, 15, 16
  )
  Fs.print_u64(r14)
  Fs.print_u64(r15)
  Fs.print_u64(r16)
  Fs.print_u64(r20)
  if b1.len >= 2 { Fs.print_u64(b1[1]) } else { Fs.print_u64(999999) }
  if b2.len >= 2 { Fs.print_u64(b2[1]) } else { Fs.print_u64(999999) }
  Fs.print_u64(r30)
  Fs.print_u64(rfp)
  s1.free()
  s2.free()
  b1.free()
  b2.free()
}
"#;

    let stress_fl = dir.join("stack_params.fl");
    std::fs::write(&stress_fl, stress_src).unwrap();
    let arm_bin = dir.join("stack_params_arm64");
    let x64_elf = dir.join("stack_params_x64.elf");

    let b_arm = Command::new(flint_bin())
        .current_dir(&root)
        .args(["build", "--no-cache", stress_fl.to_str().unwrap(), "-o", arm_bin.to_str().unwrap()])
        .output()
        .expect("build stack_params ARM64");
    assert!(
        b_arm.status.success(),
        "stack_params ARM64 build failed:\n{}{}",
        String::from_utf8_lossy(&b_arm.stdout),
        String::from_utf8_lossy(&b_arm.stderr)
    );
    let b_x64 = Command::new(flint_bin())
        .current_dir(&root)
        .args(["build", "--no-cache", "--target", "x86_64-linux", stress_fl.to_str().unwrap(), "-o", x64_elf.to_str().unwrap()])
        .output()
        .expect("build stack_params x86-64");
    assert!(
        b_x64.status.success(),
        "stack_params x86-64 build failed:\n{}{}",
        String::from_utf8_lossy(&b_x64.stdout),
        String::from_utf8_lossy(&b_x64.stderr)
    );

    let expected_stress = "1015\n1240\n1514\n10295\n165\n10235\n7724\n1686\n";
    let arm_out = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let run = Command::new(&arm_bin).output().expect("run stack_params ARM64");
        assert!(run.status.success(), "stack_params ARM64 failed: {}", String::from_utf8_lossy(&run.stderr));
        let s = String::from_utf8_lossy(&run.stdout).into_owned();
        assert_eq!(s, expected_stress, "ARM64 stack_params wrong values!");
        println!("[ARM64 stack_params]\n{s}");
        Some(s)
    } else {
        None
    };
    let x64_out = run_x64_live_if_available(&x64_elf, "stack_params");
    if let Some(x) = &x64_out {
        assert_eq!(x, expected_stress, "x86-64 stack_params wrong values!");
    }
    if let (Some(a), Some(x)) = (&arm_out, &x64_out) {
        assert_eq!(a, x, "ARM64 vs x86-64 stack-parameter output mismatch!");
    }

    // 2. Build and run `examples/verified_ring_allreduce.fl` LIVE on ARM64 AND x86-64 and compare outputs!
    // Copy into fresh `dir` so ARM64 proves completely cold and x86-64 reuses only that fresh proof cache.
    let ring_src = std::fs::read_to_string(root.join("examples/verified_ring_allreduce.fl"))
        .expect("read verified_ring_allreduce.fl");
    let ring_fl = dir.join("verified_ring_allreduce.fl");
    std::fs::write(&ring_fl, &ring_src).expect("write ring copy");
    let ring_arm = dir.join("ring_arm64");
    let ring_x64 = dir.join("ring_x64.elf");
    let rb_arm = Command::new(flint_bin())
        .current_dir(&root)
        .args(["build", ring_fl.to_str().unwrap(), "-o", ring_arm.to_str().unwrap()])
        .output()
        .expect("build ring ARM64");
    assert!(
        rb_arm.status.success(),
        "examples/verified_ring_allreduce.fl ARM64 build failed:\n{}{}",
        String::from_utf8_lossy(&rb_arm.stdout),
        String::from_utf8_lossy(&rb_arm.stderr)
    );
    let rb_x64 = Command::new(flint_bin())
        .current_dir(&root)
        .args(["build", "--target", "x86_64-linux", ring_fl.to_str().unwrap(), "-o", ring_x64.to_str().unwrap()])
        .output()
        .expect("build ring x86-64");
    assert!(
        rb_x64.status.success(),
        "examples/verified_ring_allreduce.fl x86-64 build failed:\n{}{}",
        String::from_utf8_lossy(&rb_x64.stdout),
        String::from_utf8_lossy(&rb_x64.stderr)
    );
    let expected_ring = "1\n1\n1\n1\n1\n1\n1\n0\n0\n1\n1\n1\n1\n0\n0\n";
    let r_arm_out = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let run = Command::new(&ring_arm).output().expect("run ring ARM64");
        assert!(run.status.success(), "ring ARM64 execution failed: {}", String::from_utf8_lossy(&run.stderr));
        let s = String::from_utf8_lossy(&run.stdout).into_owned();
        assert_eq!(s, expected_ring, "verified_ring_allreduce ARM64 wrong values!");
        Some(s)
    } else {
        None
    };
    let r_x64_out = run_x64_live_if_available(&ring_x64, "verified_ring_allreduce");
    if let Some(x) = &r_x64_out {
        assert_eq!(x, expected_ring, "verified_ring_allreduce x86-64 wrong values!");
    }
    if let (Some(a), Some(x)) = (&r_arm_out, &r_x64_out) {
        assert_eq!(a, x, "verified_ring_allreduce ARM64 vs x86-64 output mismatch!");
        println!("[verified_ring_allreduce ARM64 == x86-64]: {}", a.trim());
    }

    let _ = std::fs::remove_dir_all(&dir);
}
