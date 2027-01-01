#![forbid(unsafe_code)]
//! End-to-end tests: checked nonlinear arithmetic (`poly_eq`, `dm_exact`, `m_bounds`),
//! proved library lemmas (`std/arith_lemmas.fl`), native execution, strict standalone checking
//! (`flint-check-proof --source --strict-termination`), and exact machine-width overflow/div-by-0
//! enforcement across `u64`, `u32`, and signed `i64` (including negative dividends).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn checker_bin() -> PathBuf {
    let flint = flint_bin();
    flint
        .parent()
        .expect("flint bin dir")
        .join("flint-check-proof")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("flint_item6_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn run_flint(args: &[&str]) -> std::process::Output {
    Command::new(flint_bin())
        .current_dir(repo_root())
        .args(args)
        .output()
        .unwrap()
}

fn run_checker(args: &[&str]) -> std::process::Output {
    Command::new(checker_bin())
        .current_dir(repo_root())
        .args(args)
        .output()
        .unwrap()
}

fn combined_output(out: &std::process::Output) -> String {
    format!(
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn write_src(dir: &Path, name: &str, src: &str) -> PathBuf {
    let fl = dir.join(format!("{name}.fl"));
    std::fs::write(&fl, src).unwrap();
    fl
}

fn assert_rejected_with_f401(dir: &Path, tag: &str, src: &str) {
    let fl = write_src(dir, tag, src);
    let out = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
    let comb = combined_output(&out);
    assert!(
        !out.status.success() && comb.contains("F401"),
        "[{tag}] expected F401 rejection, got:\n{comb}"
    );
}

#[test]
fn item6_positive_theorems_fns_native_exec_and_strict_checker() {
    let d = tmp_dir("pos_all");
    let src = r#"
// ── Theorems: bounded u64, u32, i64 (including negative a) ───────────────────

theorem distrib_u64(a: u64, b: u64, c: u64)
  requires a <= 1000 && b <= 1000 && c <= 1000
  ensures (a + c) * b == a * b + c * b
{ omega }

theorem distrib_u32(a: u32, b: u32, c: u32)
  requires a <= 1000 && b <= 1000 && c <= 1000
  ensures (a + c) * b == a * b + c * b
{ omega }

theorem distrib_i64(a: i64, b: i64, c: i64)
  requires a >= 0 - 1000 && a <= 1000
  requires b >= 0 - 1000 && b <= 1000
  requires c >= 0 - 1000 && c <= 1000
  ensures (a + c) * b == a * b + c * b
{ omega }

theorem assoc_u64(a: u64, b: u64, c: u64)
  requires a <= 1000 && b <= 1000 && c <= 1000
  ensures (a * b) * c == a * (b * c)
{ omega }

theorem assoc_u32(a: u32, b: u32, c: u32)
  requires a <= 1000 && b <= 1000 && c <= 1000
  ensures (a * b) * c == a * (b * c)
{ omega }

theorem assoc_i64(a: i64, b: i64, c: i64)
  requires a >= 0 - 1000 && a <= 1000
  requires b >= 0 - 1000 && b <= 1000
  requires c >= 0 - 1000 && c <= 1000
  ensures (a * b) * c == a * (b * c)
{ omega }

theorem mod_mul_u64(a: u64, b: u64)
  requires a <= 1000 && b >= 1 && b <= 1000
  ensures (a * b) % b == 0
{ omega }

theorem mod_mul_u32(a: u32, b: u32)
  requires a <= 1000 && b >= 1 && b <= 1000
  ensures (a * b) % b == 0
{ omega }

theorem mod_mul_i64_signed(a: i64, b: i64)
  requires a >= 0 - 1000 && a <= 1000 && b >= 1 && b <= 1000
  ensures (a * b) % b == 0
{ omega }

theorem comm_u64(a: u64, b: u64)
  requires a <= 1000 && b <= 1000
  ensures a * b == b * a
{ omega }

theorem sub_distrib_u64(a: u64, b: u64, c: u64)
  requires a >= c && a <= 1000 && b <= 1000 && c <= 1000
  ensures (a - c) * b == a * b - c * b
{ omega }

theorem div_exact_u64(a: u64, b: u64)
  requires a <= 1000 && b >= 1 && b <= 1000
  ensures (a * b) / b == a
{ omega }

theorem div_exact_i64_signed(a: i64, b: i64)
  requires a >= 0 - 1000 && a <= 1000 && b >= 1 && b <= 1000
  ensures (a * b) / b == a
{ omega }

theorem foil_u64(a: u64, b: u64, c: u64, d: u64)
  requires a <= 1000 && b <= 1000 && c <= 1000 && d <= 1000
  ensures (a + b) * (c + d) == a * c + a * d + b * c + b * d
{ omega }

// ── Verified functions: bounded u64, u32, i64 (including negative a) ─────────

fn fn_distrib_u64(a: u64, b: u64, c: u64) -> u64
  requires a <= 1000 && b <= 1000 && c <= 1000
  ensures result == a * b + c * b
{
  (a + c) * b
} proof { omega }

fn fn_distrib_u32(a: u32, b: u32, c: u32) -> u32
  requires a <= 1000 && b <= 1000 && c <= 1000
  ensures result == a * b + c * b
{
  (a + c) * b
} proof { omega }

fn fn_distrib_i64(a: i64, b: i64, c: i64) -> i64
  requires a >= -1000 && a <= 1000
  requires b >= -1000 && b <= 1000
  requires c >= -1000 && c <= 1000
  ensures result == a * b + c * b
{
  (a + c) * b
} proof { omega }

fn fn_assoc_u64(a: u64, b: u64, c: u64) -> u64
  requires a <= 1000 && b <= 1000 && c <= 1000
  ensures result == a * (b * c)
{
  (a * b) * c
} proof { omega }

fn fn_assoc_i64(a: i64, b: i64, c: i64) -> i64
  requires a >= -1000 && a <= 1000
  requires b >= -1000 && b <= 1000
  requires c >= -1000 && c <= 1000
  ensures result == a * (b * c)
{
  (a * b) * c
} proof { omega }

fn fn_mod_mul_u64(a: u64, b: u64) -> u64
  requires a <= 1000 && b >= 1 && b <= 1000
  ensures result == 0
{
  (a * b) % b
} proof { omega }

fn fn_mod_mul_i64(a: i64, b: i64) -> i64
  requires a >= -1000 && a <= 1000 && b >= 1 && b <= 1000
  ensures result == 0
{
  (a * b) % b
} proof { omega }

fn fn_div_exact_i64(a: i64, b: i64) -> i64
  requires a >= -1000 && a <= 1000 && b >= 1 && b <= 1000
  ensures result == a
{
  (a * b) / b
} proof { omega }

fn fn_foil_u64(a: u64, b: u64, c: u64, d: u64) -> u64
  requires a <= 1000 && b <= 1000 && c <= 1000 && d <= 1000
  ensures result == a * c + a * d + b * c + b * d
{
  (a + b) * (c + d)
} proof { omega }

fn main() {
  let d1 = fn_distrib_u64(7, 13, 11)
  check d1 == 234
  let d2 = fn_distrib_u32(7 as u32, 13 as u32, 11 as u32)
  check d2 == (234 as u32)
  let d3 = fn_distrib_i64(0 - 7, 13, 11)
  check d3 == 52
  let a1 = fn_assoc_u64(3, 5, 7)
  check a1 == 105
  let a2 = fn_assoc_i64(0 - 3, 5, 0 - 7)
  check a2 == 105
  let m1 = fn_mod_mul_u64(42, 17)
  check m1 == 0
  let m2 = fn_mod_mul_i64(0 - 3, 5)
  check m2 == 0
  let q2 = fn_div_exact_i64(0 - 3, 5)
  check q2 == 0 - 3
  let f1 = fn_foil_u64(2, 3, 5, 7)
  check f1 == 60
  // Verify runtime truncating-toward-zero semantics for negative non-multiples: (-7) % 4 == -3
  let neg7: i64 = 0 - 7
  let four: i64 = 4
  check (neg7 % four) == 0 - 3
}
"#;
    let fl = write_src(&d, "item6_pos", src);
    let tr = d.join("item6_pos.trace.json");
    let exe = d.join("item6_pos.out");

    // 1. Emit proof trace with strict termination
    let exp = run_flint(&[
        "explain",
        "--proof",
        "--strict-termination",
        "--emit-proof-trace",
        tr.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    assert!(
        exp.status.success(),
        "item6 positive suite must prove cleanly:\n{}",
        combined_output(&exp)
    );
    let trace_raw = std::fs::read_to_string(&tr).unwrap();
    assert!(trace_raw.contains("\"k\":\"poly_eq\""), "trace should use checked `poly_eq`");
    assert!(trace_raw.contains("\"k\":\"dm_exact\""), "trace should use checked `dm_exact`");
    assert!(trace_raw.contains("\"k\":\"m_bounds\""), "trace should use checked `m_bounds`");

    // 2. Independently verify with zero-dep `flint-check-proof --source --strict-termination`
    let chk = run_checker(&[
        "--source",
        fl.to_str().unwrap(),
        "--strict-termination",
        tr.to_str().unwrap(),
    ]);
    assert!(
        chk.status.success(),
        "flint-check-proof --source --strict-termination failed:\n{}",
        combined_output(&chk)
    );

    // 3. Compile natively and execute all runtime checks (including negative i64 mod/div)
    let bld = run_flint(&[
        "build",
        "--no-cache",
        fl.to_str().unwrap(),
        "-o",
        exe.to_str().unwrap(),
    ]);
    assert!(
        bld.status.success(),
        "native build failed:\n{}",
        combined_output(&bld)
    );
    let run = Command::new(&exe).output().unwrap();
    assert!(
        run.status.success(),
        "native binary failed runtime checks:\n{}",
        combined_output(&run)
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item6_std_arith_lemmas_verified_and_usable() {
    let d = tmp_dir("std_arith");
    let std_lemmas = repo_root().join("std/arith_lemmas.fl");
    let tr = d.join("arith_lemmas.trace.json");

    // 1. Verify `std/arith_lemmas.fl` directly with strict checker
    let exp = run_flint(&[
        "explain",
        "--proof",
        "--strict-termination",
        "--emit-proof-trace",
        tr.to_str().unwrap(),
        std_lemmas.to_str().unwrap(),
    ]);
    assert!(
        exp.status.success(),
        "std/arith_lemmas.fl must prove cleanly:\n{}",
        combined_output(&exp)
    );
    let chk = run_checker(&[
        "--source",
        std_lemmas.to_str().unwrap(),
        "--strict-termination",
        tr.to_str().unwrap(),
    ]);
    assert!(
        chk.status.success(),
        "std/arith_lemmas.fl failed flint-check-proof:\n{}",
        combined_output(&chk)
    );

    // 2. Import `std/arith_lemmas.fl` and instantiate its proved lemmas via `use_lemma`
    let client_src = r#"
use "std/arith_lemmas.fl"

theorem client_uses_lemmas(x: u64, y: u64, z: u64)
  requires x <= 100 && y >= 1 && y <= 100 && z <= 100
  ensures (x + z) * y == x * y + z * y
  ensures (x * y) * z == x * (y * z)
  ensures (x * y) % y == 0
{
  use_lemma mul_add_distrib_u64(x, y, z)
  use_lemma mul_assoc_u64(x, y, z)
  use_lemma mul_mod_zero_u64(x, y)
  omega
}
"#;
    let client_fl = write_src(&d, "client", client_src);
    let client_tr = d.join("client.trace.json");
    let cexp = run_flint(&[
        "explain",
        "--proof",
        "--strict-termination",
        "--emit-proof-trace",
        client_tr.to_str().unwrap(),
        client_fl.to_str().unwrap(),
    ]);
    assert!(
        cexp.status.success(),
        "client using std/arith_lemmas.fl failed:\n{}",
        combined_output(&cexp)
    );
    let cchk = run_checker(&[
        "--source",
        client_fl.to_str().unwrap(),
        "--strict-termination",
        client_tr.to_str().unwrap(),
    ]);
    assert!(
        cchk.status.success(),
        "client using std/arith_lemmas.fl failed flint-check-proof:\n{}",
        combined_output(&cchk)
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item6_negative_unbounded_overflow_and_false_identities_rejected() {
    let d = tmp_dir("neg_all");

    let cases: &[(&str, &str)] = &[
        // ── Unbounded overflow in theorems ────────────────────────────────────
        (
            "thm_unb_distrib_u64",
            "theorem t(a: u64, b: u64, c: u64) ensures (a + c) * b == a * b + c * b { omega }\n",
        ),
        (
            "thm_unb_distrib_u32",
            "theorem t(a: u32, b: u32, c: u32) requires a <= 100000 && b <= 100000 && c <= 100000 ensures (a + c) * b == a * b + c * b { omega }\n",
        ),
        (
            "thm_unb_distrib_i64",
            "theorem t(a: i64, b: i64, c: i64) ensures (a + c) * b == a * b + c * b { omega }\n",
        ),
        (
            "thm_unb_assoc_u64",
            "theorem t(a: u64, b: u64, c: u64) ensures (a * b) * c == a * (b * c) { omega }\n",
        ),
        (
            "thm_unb_assoc_u32",
            "theorem t(a: u32, b: u32, c: u32) requires a <= 2000 && b <= 2000 && c <= 2000 ensures (a * b) * c == a * (b * c) { omega }\n",
        ),
        (
            "thm_unb_mod_overflow_u64",
            "theorem t(a: u64, b: u64) requires b >= 1 ensures (a * b) % b == 0 { omega }\n",
        ),
        (
            "thm_unb_mod_overflow_i64",
            "theorem t(a: i64, b: i64) requires b >= 1 ensures (a * b) % b == 0 { omega }\n",
        ),
        (
            "thm_mod_missing_b_pos",
            "theorem t(a: u64, b: u64) requires a <= 1000 && b <= 1000 ensures (a * b) % b == 0 { omega }\n",
        ),
        (
            "thm_sub_distrib_underflow",
            "theorem t(a: u64, b: u64, c: u64) requires a <= 1000 && b <= 1000 && c <= 1000 ensures (a - c) * b == a * b - c * b { omega }\n",
        ),
        // ── Unbounded overflow / div-by-zero in verified fns ──────────────────
        (
            "fn_unb_distrib_u64",
            "fn f(a: u64, b: u64, c: u64) -> u64 ensures result == a * b + c * b { (a + c) * b } proof { omega }\n",
        ),
        (
            "fn_unb_distrib_u32",
            "fn f(a: u32, b: u32, c: u32) -> u32 requires a <= 100000 && b <= 100000 && c <= 100000 ensures result == a * b + c * b { (a + c) * b } proof { omega }\n",
        ),
        (
            "fn_unb_assoc_u64",
            "fn f(a: u64, b: u64, c: u64) -> u64 ensures result == a * (b * c) { (a * b) * c } proof { omega }\n",
        ),
        (
            "fn_unb_mod_overflow_u64",
            "fn f(a: u64, b: u64) -> u64 requires b >= 1 ensures result == 0 { (a * b) % b } proof { omega }\n",
        ),
        (
            "fn_mod_missing_b_pos",
            "fn f(a: u64, b: u64) -> u64 requires a <= 1000 && b <= 1000 ensures result == 0 { (a * b) % b } proof { omega }\n",
        ),
        (
            "fn_unb_mod_i64",
            "fn f(a: i64, b: i64) -> i64 requires b >= 1 ensures result == 0 { (a * b) % b } proof { omega }\n",
        ),
        // ── False algebraic & signed mod/div identities ───────────────────────
        (
            "false_distrib_missing_factor",
            "theorem t(a: u64, b: u64, c: u64) requires a <= 100 && b <= 100 && c <= 100 ensures (a + c) * b == a * b + c { omega }\n",
        ),
        (
            "false_assoc_vs_add",
            "theorem t(a: u64, b: u64, c: u64) requires a <= 100 && b <= 100 && c <= 100 ensures (a * b) * c == a * b + c { omega }\n",
        ),
        (
            "false_mod_plus_one",
            "theorem t(a: u64, b: u64) requires a <= 100 && b >= 2 && b <= 100 ensures (a * b + 1) % b == 0 { omega }\n",
        ),
        (
            "false_mul_eq_add",
            "theorem t(a: u64, b: u64) requires a <= 100 && b <= 100 ensures a * b == a + b { omega }\n",
        ),
        (
            "false_neg_mod_euclidean",
            "theorem t(x: i64) requires x == 0 - 7 ensures x % 4 == 1 { omega }\n",
        ),
        (
            "false_neg_mod_nonneg",
            "fn g(x: i64) -> i64 ensures result >= 0 { x % 2 } proof { omega }\n",
        ),
        (
            "false_neg_div_floor",
            "fn g(x: i64) -> i64 requires x == 0 - 7 ensures result == 0 - 4 { x / 2 } proof { omega }\n",
        ),
    ];

    for (tag, src) in cases {
        assert_rejected_with_f401(&d, tag, src);
    }

    let _ = std::fs::remove_dir_all(&d);
}

/// `(name, parameters, requires, ensures, a false ensures)`. The prover must accept each `ensures`,
/// and must reject the false twin, which differs by one step.
const PRODUCTS: &[(&str, &str, &str, &str, &str)] = &[
    ("index", "a: u64, b: u64, c: u64, n: u64", "a < n && b < c && n <= 65536 && c <= 65536",
        "a * c + b < n * c", "a * c + b + 1 < n * c"),
    ("index_swapped", "a: u64, b: u64, c: u64, n: u64", "a < n && b < c && n <= 65536 && c <= 65536",
        "b + c * a < c * n", "b + c * a + c < c * n"),
    ("index_i64", "a: i64, b: i64, c: i64, n: i64",
        "0 <= a && a < n && 0 <= b && b < c && n <= 65536 && c <= 65536",
        "a * c + b < n * c", "a * c + b + 1 < n * c"),
    ("index_u32", "a: u32, b: u32, c: u32, n: u32", "a < n && b < c && n <= 60000 && c <= 60000",
        "a * c + b < n * c", "a * c + b + 1 < n * c"),
    ("monotone", "a: u64, b: u64, c: u64, n: u64", "a <= n && b <= c && n <= 65536 && c <= 65536",
        "a * b <= n * c", "a * b < n * c"),
    ("square", "a: u64, b: u64", "a < b && b <= 65536", "a * a < b * b", "a * a + 2 * a + 1 < b * b"),
    ("bound", "a: u64, b: u64", "a < 1000 && b < 1000", "a * b <= 998001", "a * b <= 998000"),
    ("distribute", "a: u64, b: u64, c: u64", "a <= 1000 && b <= 1000 && c <= 1000",
        "a * (b + c) == a * b + a * c", "a * (b + c) == a * b + c"),
    ("negative", "a: i64, b: i64", "a < 0 && a >= 0 - 1000 && b < 0 && b >= 0 - 1000",
        "a * b >= 1", "a * b >= 2"),
    ("quotient", "a: u64, b: u64, c: u64", "b < c && a <= 65536 && c <= 65536",
        "(a * c + b) / c == a", "(a * c + b + 1) / c == a"),
    ("remainder", "a: u64, b: u64, c: u64", "b < c && a <= 65536 && c <= 65536",
        "(a * c + b) % c == b", "(a * c + b + 1) % c == b + 1"),
    ("one_cell", "a: u64, b: u64, q: u64, r: u64, c: u64",
        "b < c && r < c && a <= 65536 && q <= 65536 && c <= 65536 && a * c + b == q * c + r",
        "a == q && b == r", "a == q && b < r"),
    ("blocks", "i: u64, j: u64, s: u64, l: u64", "i < j && l <= s && s <= 65536 && j <= 65536",
        "i * s + l <= j * s", "i * s + l < j * s"),
    ("three_sizes", "i: u64, j: u64, k: u64, a: u64, b: u64, c: u64",
        "i < a && j < b && k < c && a <= 1000 && b <= 1000 && c <= 1000",
        "(i * b + j) * c + k < a * b * c", "(i * b + j) * c + k + 1 < a * b * c"),
];

fn product_theorem(name: &str, params: &str, req: &str, ens: &str) -> String {
    format!("theorem {name}({params})\n  requires {req}\n  ensures {ens}\n{{ omega }}\n\n")
}

const GRID: &str = r#"
fn cell(m: Slice<u32>, rows: usize, cols: usize, r: usize, c: usize) -> u32
  requires rows <= 65536 && cols <= 65536 && m.len == rows * cols
  requires r < rows && c < cols
{
  m[r * cols + c]
} proof { omega }

fn fill(inout m: Buf<u32>, rows: usize, cols: usize)
  requires rows <= 65536 && cols <= 65536 && m.len == rows * cols
{
  let mut r: usize = 0
  while r < rows
    invariant r <= rows && m.len == rows * cols && rows <= 65536 && cols <= 65536
    decreases rows - r
  {
    let mut c: usize = 0
    while c < cols
      invariant c <= cols && r < rows && m.len == rows * cols && rows <= 65536 && cols <= 65536
      decreases cols - c
    {
      m[r * cols + c] = 7
      c = c + 1
    }
    r = r + 1
  }
} proof { omega }
"#;

#[test]
fn products_of_bounded_variables_are_proved_and_checked() {
    let d = tmp_dir("products");
    let mut src = GRID.to_string();
    for (name, params, req, ens, _) in PRODUCTS {
        src.push_str(&product_theorem(name, params, req, ens));
    }
    let fl = write_src(&d, "products", &src);
    let trace = d.join("products.json");
    let out = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
    assert!(out.status.success(), "{}", combined_output(&out));
    let out = run_flint(&[
        "explain", "--proof", "--no-cache", "--emit-proof-trace", trace.to_str().unwrap(), fl.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "{}", combined_output(&out));
    let out = run_checker(&[trace.to_str().unwrap(), "--source", fl.to_str().unwrap()]);
    assert!(out.status.success(), "{}", combined_output(&out));
}

#[test]
fn false_twins_of_products_are_rejected() {
    let d = tmp_dir("products_false");
    let mut src = String::new();
    for (name, params, req, _, twin) in PRODUCTS {
        src.push_str(&product_theorem(name, params, req, twin));
    }
    let fl = write_src(&d, "products_false", &src);
    let out = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
    let comb = combined_output(&out);
    assert!(!out.status.success(), "{comb}");
    for (name, ..) in PRODUCTS {
        // The error is at the `{ omega }` of the theorem.
        let start = src.find(&format!("theorem {name}(")).unwrap();
        let line = src[..start].lines().count() + 4;
        assert!(comb.contains(&format!("products_false.fl:{line}:")), "`{name}` is false but accepted:\n{comb}");
    }

    // One column too far, and one row too far.
    assert_rejected_with_f401(&d, "column", &GRID.replace("requires r < rows && c < cols", "requires r < rows && c <= cols"));
    assert_rejected_with_f401(&d, "row", &GRID.replace("requires r < rows && c < cols", "requires r <= rows && c < cols"));
    assert_rejected_with_f401(&d, "loop", &GRID.replace("m[r * cols + c] = 7", "m[r * cols + c + 1] = 7"));
    // With no limit on the sizes, the product can overflow.
    assert_rejected_with_f401(&d, "overflow", "theorem t(a: u64, b: u64, c: u64, n: u64)\n  requires a < n && b < c\n  ensures a * c + b < n * c\n{ omega }\n");
}
