#![forbid(unsafe_code)]
//! End-to-end tests for top-level `const` values in proofs:
//!   - Integer (`u8`..`u128`, `i8`..`i128`, `usize`, `isize`) and `bool` `const` declarations
//!   - Constant expressions (`1 << 16`, `1024 * 64`, `A + 1`, signed unary `-`, lossless casts)
//!   - `const` in `fn` / `impl` method `requires`, `ensures`, `invariant`, `decreases`, `assert`, body
//!   - `const` in `spec fn` bodies & contracts
//!   - `const` in `theorem` / `lemma` `requires`, `ensures`, and `proof` blocks
//!   - Imported `const` declarations (`use "..."`)
//!   - Soundness: local parameter / `let` / `for` / `forall` / `intro` / callee-contract shadowing
//!   - Cache soundness: changing a `const` value invalidates cached proofs (`prog_ctx_digest`)
//!   - Parity: every positive test passes `flint check`, `flint explain --proof --strict-termination
//!     --emit-proof-trace`, standalone `flint-check-proof --source --strict-termination`, AND compiled
//!     execution; every negative test is rejected with `F401` by `flint` AND rejected by standalone
//!     `flint-check-proof --source --strict-termination`.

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
        "flint_const_proof_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn verify_check_build_and_run_files(tag: &str, files: &[(&str, &str)], entry: &str) {
    let d = tmp_dir(tag);
    for (name, content) in files {
        let p = d.join(name);
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&p, content).unwrap();
    }
    let fl = d.join(entry);
    let tr = d.join(format!("{tag}.json"));
    let bin = d.join(format!("{tag}_bin"));

    // 1. `flint check --no-cache`
    let chk0 = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", "--no-cache", fl.to_str().unwrap()])
        .output()
        .expect("spawn flint check");
    assert!(
        chk0.status.success(),
        "[{tag}] flint check failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&chk0.stdout),
        String::from_utf8_lossy(&chk0.stderr)
    );

    // 2. `flint explain --proof --strict-termination --emit-proof-trace`
    let exp = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "explain",
            "--proof",
            "--strict-termination",
            "--emit-proof-trace",
            tr.to_str().unwrap(),
            fl.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof");
    assert!(
        exp.status.success(),
        "[{tag}] flint explain --proof --strict-termination failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&exp.stdout),
        String::from_utf8_lossy(&exp.stderr)
    );

    // 3. Standalone `flint-check-proof --source --strict-termination`
    let chk = Command::new(check_proof_bin())
        .args([
            tr.to_str().unwrap(),
            "--source",
            fl.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .expect("spawn flint-check-proof");
    let chk_out = String::from_utf8_lossy(&chk.stdout).to_string();
    let chk_err = String::from_utf8_lossy(&chk.stderr).to_string();
    assert!(
        chk.status.success(),
        "[{tag}] flint-check-proof --source --strict-termination REJECTED valid trace:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "[{tag}] expected strict source-bound OK, got:\n{chk_out}"
    );

    // 4. Build native binary and execute it
    let bld = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "build",
            "--no-cache",
            "-o",
            bin.to_str().unwrap(),
            fl.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint build");
    assert!(
        bld.status.success(),
        "[{tag}] flint build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr)
    );

    let run = Command::new(&bin).output().expect("run compiled binary");
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        run.status.success(),
        "[{tag}] compiled binary failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
        run.status,
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

fn verify_check_build_and_run(tag: &str, src: &str) {
    let entry = format!("{tag}.fl");
    verify_check_build_and_run_files(tag, &[(&entry, src)], &entry);
}

fn assert_rejected_both(tag: &str, src: &str, kind: &str, item: &str, obligation: &str) {
    let d = tmp_dir(tag);
    let fl = d.join(format!("{tag}.fl"));
    let tr = d.join(format!("{tag}_forged.json"));
    std::fs::write(&fl, src).unwrap();

    // 1. `flint check --no-cache` MUST fail with F401
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", "--no-cache", fl.to_str().unwrap()])
        .output()
        .expect("spawn flint check");
    let comb = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "[{tag}] UNSOUND: flint accepted false/unsafe program!\n{comb}"
    );
    assert!(
        comb.contains("F401"),
        "[{tag}] expected F401 from flint, got:\n{comb}"
    );

    // 2. Standalone `flint-check-proof --source --strict-termination` MUST reject forged trace
    let forged = format!(
        r#"{{"format":"flint-proof-trace-v1","source":"{tag}.fl","vcs":[{{"kind":"{kind}","item":"{item}","obligation":"{obligation}","arr_bounds":{{}},"hyps":[],"goal":{{"k":"T"}},"proof":{{"k":"true"}}}}]}}"#
    );
    std::fs::write(&tr, forged).unwrap();
    let chk = Command::new(check_proof_bin())
        .args([
            tr.to_str().unwrap(),
            "--source",
            fl.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .expect("spawn flint-check-proof");
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !chk.status.success(),
        "[{tag}] UNSOUND: flint-check-proof accepted forged trace!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
}

#[test]
fn const_basic_limit_and_expressions() {
    let src = r#"
const LIMIT: u64 = 100
const PAGE_SHIFT: u64 = 16
const PAGE_SIZE: u64 = 1 << 16
const BLOCK_SIZE: u64 = 1024 * 64
const NEXT_LIMIT: u64 = LIMIT + 1
const BYTE_LIMIT: u8 = 200
const WIDE_LIMIT: u64 = BYTE_LIMIT as u64

fn inc_bounded(x: u64) -> u64
    requires x < LIMIT
    ensures result <= 100
    ensures result < NEXT_LIMIT
{
    x + 1
} proof {
    omega
}

fn page_check(n: u64) -> u64
    requires n < 10
    ensures result == n * 65536
    ensures result < 10 * BLOCK_SIZE
{
    assert PAGE_SIZE == BLOCK_SIZE
    assert PAGE_SIZE == 65536
    assert WIDE_LIMIT == 200
    n * PAGE_SIZE
} proof {
    omega
}

fn shift_by_const(x: u64) -> u64
    requires x < 1024
    ensures result == x * 65536
{
    x << PAGE_SHIFT
} proof {
    omega
}

fn main() {
    check inc_bounded(99) == 100
    check page_check(3) == 196608
    check shift_by_const(2) == 131072
}
"#;
    verify_check_build_and_run("basic_exprs", src);
}

#[test]
fn const_signed_negative_and_128bit() {
    let src = r#"
const NEG_OFFSET: i64 = -42
const MIN_I8: i8 = -128
const BASE_I64: i64 = -100
const SHIFTED_I64: i64 = BASE_I64 + 58
const BIG_U128: u128 = 18446744073709551715
const NEG_I128: i128 = -1000000000000000000000

fn add_neg_offset(x: i64) -> i64
    requires x >= 100 && x <= 1000
    ensures result == x - 42
    ensures result >= 58
{
    assert NEG_OFFSET == SHIFTED_I64
    assert MIN_I8 == -128
    x + NEG_OFFSET
} proof {
    omega
}

fn add_big_u128(x: u128) -> u128
    requires x <= 50
    ensures result >= 18446744073709551715
    ensures result <= 18446744073709551765
{
    x + BIG_U128
} proof {
    omega
}

fn add_neg_i128(x: i128) -> i128
    requires x == 1000000000000000000000
    ensures result == 0
{
    x + NEG_I128
} proof {
    omega
}

fn call_big_u128() -> u128
    ensures result >= 18446744073709551715 && result <= 18446744073709551765
{
    add_big_u128(5)
} proof {
    omega
}

fn call_neg_i128() -> i128
    ensures result == 0
{
    add_neg_i128(1000000000000000000000)
} proof {
    omega
}

fn main() {
    check add_neg_offset(100) == 58
    check call_big_u128() == 18446744073709551720
    check call_neg_i128() == 0
}
"#;
    verify_check_build_and_run("signed_and_128", src);
}

#[test]
fn const_in_theorem_lemma_spec_fn_and_loops() {
    let src = r#"
const CAP: u64 = 64
const STEP: u64 = 4
const HALF: u64 = CAP / 2

spec fn in_cap(x: u64) -> bool {
    x < CAP
}

spec fn capped_add(x: u64) -> u64
    requires in_cap(x)
{
    x + STEP
}

theorem cap_half_relation(x: u64)
    requires x < HALF
    ensures x + HALF < CAP
    ensures in_cap(x + HALF)
{
    assert HALF == 32
    omega
}

lemma step_preserves_bound(x: u64)
    requires x + STEP <= CAP
    ensures x <= 60
{
    omega
}

fn use_spec_and_while(n: u64) -> u64
    requires n <= CAP
    ensures result == n
{
    let mut i: u64 = 0
    while i < n
        invariant i <= n
        invariant i <= CAP
        decreases CAP - i
    {
        i = i + 1
    }
    i
} proof {
    omega
}

fn use_for_const_bound() -> usize
    ensures result == 64
{
    let mut acc: usize = 0
    for k in 0..64
        invariant acc == k
        invariant k <= CAP as usize
    {
        acc = acc + 1
    }
    acc
} proof {
    omega
}

fn use_spec_fn(x: u64) -> u64
    requires in_cap(x)
    ensures result == capped_add(x)
    ensures result < 68
{
    x + STEP
} proof {
    omega
}

fn call_spec_fn() -> u64
    ensures result == 14
{
    use_spec_fn(10)
} proof {
    omega
}

fn main() {
    check use_spec_and_while(40) == 40
    check use_for_const_bound() == 64
    check call_spec_fn() == 14
}
"#;
    verify_check_build_and_run("theorem_spec_loop", src);
}

#[test]
fn const_bool_and_impl_method() {
    let src = r#"
const ENABLED: bool = true
const DISABLED: bool = false
const MAX_VAL: u64 = 50

struct Counter {
    val: u64
}

impl Counter {
    fn bump(self, delta: u64) -> u64
        requires ENABLED
        requires !DISABLED
        requires self.val + delta <= MAX_VAL
        ensures result <= 50
    {
        if ENABLED {
            self.val + delta
        } else {
            0
        }
    } proof {
        omega
    }
}

fn check_bool_const(flag: bool) -> u64
    requires flag == ENABLED
    ensures result == 1
{
    if flag && !DISABLED {
        1
    } else {
        0
    }
} proof {
    omega
}

fn main() {
    let c: Counter = Counter { val: 20 }
    check c.bump(30) == 50
    check check_bool_const(true) == 1
}
"#;
    verify_check_build_and_run("bool_and_impl", src);
}

#[test]
fn const_imported_across_files() {
    let defs = r#"
pub const SHARED_LIMIT: u64 = 256
pub const DOUBLE_LIMIT: u64 = SHARED_LIMIT * 2
pub const FEATURE_ON: bool = true
"#;
    let main_fl = r#"
use "defs.fl"

theorem imported_const_math(x: u64)
    requires x < SHARED_LIMIT
    ensures x * 2 < DOUBLE_LIMIT
{
    omega
}

fn clamp_imported(x: u64) -> u64
    requires FEATURE_ON
    ensures result <= 256
{
    if x > SHARED_LIMIT {
        SHARED_LIMIT
    } else {
        x
    }
} proof {
    omega
}

fn main() {
    check clamp_imported(500) == 256
    check clamp_imported(10) == 10
}
"#;
    verify_check_build_and_run_files(
        "imported_consts",
        &[("defs.fl", defs), ("main.fl", main_fl)],
        "main.fl",
    );
}

#[test]
fn const_local_shadowing_is_sound() {
    let src = r#"
const K: u64 = 5

fn param_shadows_const(K: u64) -> u64
    ensures result == K
{
    K
} proof {
    omega
}

fn let_shadows_const(x: u64) -> u64
    requires x < 100
    ensures result == x + 5
{
    let orig: u64 = K
    let K: u64 = x
    K + orig
} proof {
    omega
}

fn callee_uses_global_k(x: u64) -> u64
    requires x < 100
    ensures result == x + K
{
    x + K
} proof {
    omega
}

fn caller_shadows_k_calling_callee(K: u64) -> u64
    requires K < 100
    ensures result == K + 5
{
    callee_uses_global_k(K)
} proof {
    omega
}

theorem forall_shadows_const(n: usize)
    requires n == 10
    ensures forall K in 0..n: K < 10
{
    omega
}

fn main() {
    check param_shadows_const(99) == 99
    check let_shadows_const(10) == 15
    check caller_shadows_k_calling_callee(12) == 17
}
"#;
    verify_check_build_and_run("shadowing_ok", src);
}

#[test]
fn negative_false_claims_and_shadowing_rejected() {
    // 1. False claim using const (`result == LIMIT + 1` when returning `LIMIT`)
    assert_rejected_both(
        "false_const_claim",
        r#"
const LIMIT: u64 = 100
fn bad() -> u64
    ensures result == LIMIT + 1
{
    LIMIT
} proof {
    omega
}
"#,
        "fn",
        "bad",
        "entry_and_postcondition",
    );

    // 2. Shadowed parameter falsely claiming `K == 5` (MUST NOT substitute global `const K = 5`!)
    assert_rejected_both(
        "shadowed_param_false",
        r#"
const K: u64 = 5
fn bad_shadow(K: u64) -> u64
    ensures result == 5
{
    K
} proof {
    omega
}
"#,
        "fn",
        "bad_shadow",
        "entry_and_postcondition",
    );

    // 3. Shadowed `let` falsely claiming `K == 5`
    assert_rejected_both(
        "shadowed_let_false",
        r#"
const K: u64 = 5
fn bad_let_shadow(x: u64) -> u64
    ensures result == 5
{
    let K: u64 = x
    K
} proof {
    omega
}
"#,
        "fn",
        "bad_let_shadow",
        "entry_and_postcondition",
    );

    // 4. Shadowed `forall` binder falsely claiming `K == 5`
    assert_rejected_both(
        "shadowed_forall_false",
        r#"
const K: u64 = 5
theorem bad_forall_shadow(n: usize)
    requires n == 10
    ensures forall K in 0..n: K == 5
{
    omega
}
"#,
        "theorem",
        "bad_forall_shadow",
        "goal",
    );

    // 5. Contradictory `requires` using `bool` const (`const OFF: bool = false; requires OFF`)
    assert_rejected_both(
        "contradictory_bool_const_req",
        r#"
const OFF: bool = false
fn bad_req(x: u64) -> u64
    requires OFF
    ensures result == 0
{
    x
} proof {
    omega
}
"#,
        "fn",
        "bad_req",
        "entry_and_postcondition",
    );

    // 6. False theorem using negative signed const
    assert_rejected_both(
        "false_neg_const_theorem",
        r#"
const NEG: i64 = -10
theorem bad_neg()
    ensures NEG > 0
{
    omega
}
"#,
        "theorem",
        "bad_neg",
        "goal",
    );
}

#[test]
fn cache_invalidates_when_const_value_changes() {
    let d = tmp_dir("cache_inval");
    let fl = d.join("prog.fl");

    let v1 = r#"
const LIMIT: u64 = 100

fn f(x: u64) -> u64
    requires x < LIMIT
    ensures result <= 100
{
    x + 1
} proof {
    omega
}

fn main() {
    check f(99) == 100
}
"#;
    std::fs::write(&fl, v1).unwrap();

    // First run populates `<d>/.flint/proof_cache`
    let run1 = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", fl.to_str().unwrap()])
        .output()
        .expect("spawn flint check v1");
    assert!(
        run1.status.success(),
        "v1 (LIMIT = 100) must verify:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run1.stdout),
        String::from_utf8_lossy(&run1.stderr)
    );

    let cache_dir = d.join(".flint").join("proof_cache");
    assert!(
        cache_dir.is_dir(),
        "expected proof cache directory to exist at {}",
        cache_dir.display()
    );
    let cache_entries: Vec<_> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .filter_map(Result::ok)
        .collect();
    assert!(
        !cache_entries.is_empty(),
        "expected at least one proof cache entry after v1 verification"
    );

    // Second run with same file (warm cache) succeeds
    let run2 = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", fl.to_str().unwrap()])
        .output()
        .expect("spawn flint check v1 warm");
    assert!(run2.status.success(), "warm cache check must succeed");

    // Now change ONLY `const LIMIT` from `100` to `200`; `fn f` is byte-for-byte identical!
    let v2 = v1.replace("const LIMIT: u64 = 100", "const LIMIT: u64 = 200");
    assert_ne!(v1, v2);
    std::fs::write(&fl, &v2).unwrap();

    // Re-run WITH the same cache directory — MUST invalidate and FAIL with F401!
    let run3 = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", fl.to_str().unwrap()])
        .output()
        .expect("spawn flint check v2");
    let comb3 = format!(
        "{}\n{}",
        String::from_utf8_lossy(&run3.stdout),
        String::from_utf8_lossy(&run3.stderr)
    );
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !run3.status.success(),
        "SOUNDNESS BUG: stale proof cache accepted LIMIT=200 for `ensures result <= 100`!\n{comb3}"
    );
    assert!(
        comb3.contains("F401"),
        "expected F401 after changing LIMIT to 200, got:\n{comb3}"
    );
}
