//! Mutation testing suite for Flint's Tier-2 formal verification kernel (`flint-proof`:
//! WP VCG + `omega` LIA/Forall solver + Lean-style `theorem`/`lemma` checker).
//!
//! Includes TWO complementary layers:
//! 1. **60+ targeted semantic & soundness mutants** covering:
//!    - SIMD strides, `RangeCount`, modular calls
//!    - Loop invariants (broken base case, broken inductive step, missing exit implication,
//!      circular postcondition rejection, array havoc soundness)
//!    - Termination (`decreases` missing, non-decreasing, increasing, unsigned underflow wrap)
//!    - Quantified slice invariants (`forall` off-by-one `0..=k`, wrong range instantiation,
//!      monotonicity violation, dropped sortedness, binary search bugs, safetensors validator bugs)
//!    - Unsigned overflow (`+`, `-`, `*`, `<<`, overlapping `|`), unverified `sorry` rejection,
//!      circular/forward lemmas, broken `induction` base/step, and broken `by_cases`.
//! 2. **Mechanical AST mutation suite**: automatically walks EVERY verified `FnDecl` across ALL FOUR
//!    verified examples (`fscan.fl`, `verified_algorithms.fl`, `verified_safetensors_validator.fl`,
//!    `verified_binary_search_varint.fl`) and mutates EVERY `requires` clause, binary operator, and
//!    integer literal in the body. Every survivor must be explicitly audited as a genuine equivalent
//!    mutant (or the test fails!).

use flint_check::check;
use flint_proof::{verify_program, verify_program_with_options, VerifyOptions};
use flint_syntax::{parse, BinOp, Block, Expr, ExprKind, FnDecl, Item, LValue, Program, Stmt};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn assert_verifies_into_fresh_cache(label: &str, src: &str, cache_dir: &std::path::Path) {
    let prog = parse(src).unwrap_or_else(|e| panic!("[{label}] parse failed: {e:?}"));
    let _ = check(&prog).unwrap_or_else(|e| panic!("[{label}] check failed: {e:?}"));
    let report = verify_program(&prog, Some(cache_dir))
        .unwrap_or_else(|e| panic!("[{label}] baseline unexpectedly failed verification: {e:?}"));
    assert!(
        report.records.iter().all(|r| !r.cache_hit),
        "[{label}] baseline verification must run 100% cold (found unexpected cache hit)"
    );
}

fn is_mutant_killed_single_worker(prog: &Program, cache_dir: Option<&std::path::Path>) -> bool {
    if check(prog).is_err() {
        return true;
    }
    let opts = VerifyOptions {
        max_workers: Some(1),
        ..Default::default()
    };
    verify_program_with_options(prog, cache_dir, opts).is_err()
}

#[test]
fn prover_mutation_suite_kills_100_percent_of_invalid_mutants() {
    let fscan_src =
        std::fs::read_to_string(repo_root().join("examples/fscan.fl")).expect("read fscan.fl");
    let algos_src = std::fs::read_to_string(repo_root().join("examples/verified_algorithms.fl"))
        .expect("read verified_algorithms.fl");
    let st_src = std::fs::read_to_string(repo_root().join("examples/verified_safetensors_validator.fl"))
        .expect("read verified_safetensors_validator.fl");
    let bsv_src = std::fs::read_to_string(repo_root().join("examples/verified_binary_search_varint.fl"))
        .expect("read verified_binary_search_varint.fl");

    let cache_dir =
        std::env::temp_dir().join(format!("flint_pm_targeted_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    std::fs::create_dir_all(&cache_dir).expect("create temp proof cache");

    assert_verifies_into_fresh_cache("baseline_fscan", &fscan_src, &cache_dir);
    assert_verifies_into_fresh_cache("baseline_verified_algorithms", &algos_src, &cache_dir);
    assert_verifies_into_fresh_cache("baseline_verified_safetensors", &st_src, &cache_dir);
    assert_verifies_into_fresh_cache(
        "baseline_verified_binary_search_varint",
        &bsv_src,
        &cache_dir,
    );

    let mut tasks: Vec<(String, String, bool)> = Vec::new();

    // 1. Existing fscan SIMD/RangeCount mutants
    let fscan_mutants: &[(&str, &str, &str)] = &[
        ("fscan_drop_overflow_req", "  requires xs.len <= 18446744073709551599\n", ""),
        ("fscan_stride_15", "i = i + 16", "i = i + 15"),
        ("fscan_stride_17", "i = i + 16", "i = i + 17"),
        ("fscan_stride_0", "i = i + 16", "i = i + 0"),
        ("fscan_simd_extra_1", "total = total + mask.count()", "total = total + mask.count() + 1"),
        ("fscan_simd_skip_add", "total = total + mask.count()", "total = total + 0"),
        ("fscan_tail_plus_2", "total = total + 1", "total = total + 2"),
        ("fscan_tail_skip_inc", "total = total + 1", "total = total + 0"),
        ("fscan_wrong_init_total", "let mut total: usize = 0", "let mut total: usize = 1"),
        ("fscan_wrong_init_i", "let mut i: usize = 0", "let mut i: usize = 1"),
        ("fscan_drop_tail_loop", "while i < xs.len", "while i < 0"),
        ("fscan_wrong_decreases", "decreases xs.len - i", "decreases i"),
    ];
    for &(name, from, to) in fscan_mutants {
        assert!(fscan_src.contains(from), "pattern `{from}` missing for mutant `{name}`");
        tasks.push((name.to_string(), fscan_src.replacen(from, to, 1), true));
    }

    // 2. Existing verified_algorithms mutants
    let algo_mutants: &[(&str, &str, &str)] = &[
        ("clamp_wrong_branch", "if x < lo {\n    return lo", "if x < lo {\n    return x"),
        ("clamp_drop_req", "fn clamp(x: usize, lo: usize, hi: usize) -> usize\n  requires lo <= hi", "fn clamp(x: usize, lo: usize, hi: usize) -> usize"),
        ("abs_diff_wrong_sub", "return a - b", "return b - a"),
        ("min3_wrong_cmp", "if b < m {", "if b > m {"),
        ("ring_next_no_wrap", "if next < cap {\n    return next\n  }\n  0", "if next <= cap {\n    return next\n  }\n  0"),
        ("sat_sub_wrong_else", "if a >= b {\n    return a - b\n  }\n  0", "if a >= b {\n    return a - b\n  }\n  1"),
        ("count_up_to_off_by_one", "acc = acc + 1", "acc = acc + 2"),
        ("clamped_step_drop_overflow_req", "requires lo <= hi && x < 18446744073709551615", "requires lo <= hi"),
        ("binary_search_mid_drop_req", "fn binary_search_mid(lo: usize, hi: usize) -> usize\n  requires lo < hi", "fn binary_search_mid(lo: usize, hi: usize) -> usize"),
        ("binary_search_mid_off_by_one", "lo + (hi - lo) / 2", "hi + (hi - lo) / 2"),
        ("align_up_16_drop_overflow_req", "requires n <= 18446744073709551600\n", ""),
        ("align_up_16_wrong_pad", "((n + 15) / 16) * 16", "((n + 14) / 16) * 16"),
        ("prime_mod_wrong_bound", "ensures result < 131071", "ensures result < 131070"),
        ("bitmask_word_idx_drop_req", "requires tok_id < vocab_size\n", ""),
        ("safetensors_data_end_off_by_one", "{\n  8 + header_len + end", "{\n  9 + header_len + end"),
    ];
    for &(name, from, to) in algo_mutants {
        assert!(algos_src.contains(from), "pattern `{from}` missing for mutant `{name}`");
        tasks.push((name.to_string(), algos_src.replacen(from, to, 1), true));
    }

    // 3. Safetensors validator semantic mutants
    let st_mutants: &[(&str, &str, &str)] = &[
        ("safetensors_skip_overlap_check", "if prev_end > s {\n        return 0\n      }", "if prev_end > 18446744073709551615 {\n        return 0\n      }"),
        ("safetensors_skip_payload_check", "if s > e || e > payload_len {", "if s > e {"),
        ("safetensors_skip_span_order", "if s > e || e > payload_len {", "if e > payload_len {"),
        ("safetensors_skip_mul_overflow_guard", "if elem_count > max_elems {\n    return 0\n  }", ""),
        ("safetensors_wrong_decreases_inc", "\n    decreases starts.len - i", "\n    decreases i"),
    ];
    for &(name, from, to) in st_mutants {
        assert!(st_src.contains(from), "pattern `{from}` missing for mutant `{name}`");
        tasks.push((name.to_string(), st_src.replacen(from, to, 1), true));
    }

    // 4. Binary search & LEB128 semantic mutants
    let bsv_mutants: &[(&str, &str, &str)] = &[
        ("bsearch_drop_sorted_req", "fn binary_search(xs: Slice<u64>, target: u64) -> usize\n  requires forall k in 0..xs.len - 1: xs[k] <= xs[k + 1]", "fn binary_search(xs: Slice<u64>, target: u64) -> usize"),
        ("bsearch_mid_overflow_bug", "let mid = lo + ((hi - lo) >> 1)", "let mid = (lo + hi) >> 1"),
        ("bsearch_stagnant_lo_nonterm", "lo = mid + 1", "lo = mid"),
        ("bsearch_underflow_hi", "hi = mid\n    }", "hi = mid - 1\n    }"),
        ("bsearch_wrong_decreases_underflow", "\n    decreases hi - lo", "\n    decreases lo - hi"),
        ("leb128_u32_too_tight_max_len", "ensures result >= 1 && result <= 5", "ensures result >= 1 && result <= 4"),
        ("leb128_u64_too_tight_max_len", "ensures result >= 1 && result <= 10", "ensures result >= 1 && result <= 9"),
        ("leb128_u32_stagnant_shift", "v = v >> 7", "v = v >> 0"),
    ];
    for &(name, from, to) in bsv_mutants {
        assert!(bsv_src.contains(from), "pattern `{from}` missing for mutant `{name}`");
        tasks.push((name.to_string(), bsv_src.replacen(from, to, 1), true));
    }

    // 5. Targeted standalone soundness mutants: loop invariants, termination, `forall`, overflow,
    //    `theorem`/`lemma` circularity, `induction`, `by_cases`, and `sorry`!
    let standalone_mutants: &[(&str, &str)] = &[
        // Unsigned overflow & underflow & shifts & overlapping OR
        ("standalone_u64_add_overflow", r#"
fn inc_wrap(x: u64) -> u64
  ensures result > x
{ x + 1 } proof { omega }
"#),
        ("standalone_u64_sub_underflow", r#"
fn dec_underflow(x: u64) -> u64
  ensures result < x
{ x - 1 } proof { omega }
"#),
        ("standalone_u64_shl_overflow", r#"
fn shl_wrap(x: u64) -> u64
  ensures result >= x
{ x << 4 } proof { omega }
"#),
        ("standalone_u64_mul_overflow", r#"
fn mul_wrap(a: u64, b: u64) -> u64
  ensures result >= 0
{ a * b } proof { omega }
"#),
        ("standalone_bitor_overlap_bug", r#"
fn bad_or(x: u64) -> u64
  requires x <= 255
  ensures result == x + 128
{ x | 128 } proof { omega }
"#),
        // Loop invariants: broken base case, broken inductive step, missing exit implication, circularity, array havoc
        ("loop_broken_base_case", r#"
fn bad_base(n: usize) -> usize
  ensures result == n
{
  let mut i: usize = 1
  let mut acc: usize = 0
  while i < n
    invariant i <= n && acc == i
    decreases n - i
  {
    acc = acc + 1
    i = i + 1
  }
  acc
} proof { omega }
"#),
        ("loop_broken_inductive_step", r#"
fn bad_step(n: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  let mut acc: usize = 0
  while i < n
    invariant i <= n && acc == i
    decreases n - i
  {
    acc = acc + 1
    i = i + 2
  }
  acc
} proof { omega }
"#),
        ("loop_missing_exit_implication", r#"
fn weak_inv(n: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  let mut acc: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    acc = acc + 1
    i = i + 1
  }
  acc
} proof { omega }
"#),
        ("loop_circular_postcondition_rejected", r#"
fn circular_loop(n: usize) -> usize
  ensures result == n + 1
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    i = i + 1
  }
  i
} proof { omega }
"#),
        ("loop_missing_invariant", r#"
fn no_inv(n: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    decreases n - i
  {
    i = i + 1
  }
  i
} proof { omega }
"#),
        ("loop_array_havoc_soundness", r#"
fn bad_arr_havoc(inout out: [5]u8) -> usize
  ensures out[0] == 0
{
  out[0] = 0
  let mut i: usize in 0..=4 = 0
  while i < 4
    invariant i <= 4
    decreases 4 - i
  {
    out[i] = 99
    i = i + 1
  }
  i
} proof { omega }
"#),
        // Termination: missing, constant non-decreasing, increasing, underflow wrap
        ("term_missing_decreases", r#"
fn no_dec(n: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
  {
    i = i + 1
  }
  i
} proof { omega }
"#),
        ("term_constant_non_decreasing", r#"
fn const_dec(n: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n
  {
    i = i + 1
  }
  i
} proof { omega }
"#),
        ("term_increasing_measure", r#"
fn inc_dec(n: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases i
  {
    i = i + 1
  }
  i
} proof { omega }
"#),
        ("term_underflow_wrap_measure", r#"
fn wrap_dec(n: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases i - n
  {
    i = i + 1
  }
  i
} proof { omega }
"#),
        // Quantified slice bounds: off-by-one `0..=k`, wrong range instantiation, wrong monotonicity
        ("forall_off_by_one_inclusive", r#"
theorem bad_inclusive(xs: Slice<u64>, k: usize, target: u64)
  requires k < xs.len
  requires forall i in 0..k: xs[i] < target
  ensures forall i in 0..=k: xs[i] < target
{ omega }
"#),
        ("forall_off_by_one_ext_plus_2", r#"
theorem bad_ext2(xs: Slice<u64>, k: usize, target: u64)
  requires k + 1 < xs.len
  requires forall i in 0..k: xs[i] < target
  requires xs[k] < target
  ensures forall i in 0..k + 2: xs[i] < target
{ omega }
"#),
        ("forall_wrong_instantiation_at_hi", r#"
theorem bad_inst_hi(xs: Slice<u64>, k: usize)
  requires k < xs.len
  requires forall i in 0..k: xs[i] <= 10
  ensures xs[k] <= 10
{ omega }
"#),
        ("forall_wrong_instantiation_below_lo", r#"
theorem bad_inst_lo(xs: Slice<u64>, k: usize)
  requires k <= xs.len && xs.len >= 1
  requires forall i in 1..k: xs[i] <= 10
  ensures xs[0] <= 10
{ omega }
"#),
        ("forall_monotonicity_wider_hi", r#"
theorem bad_mono_hi(xs: Slice<u64>, lo: usize, hi: usize)
  requires lo <= hi && hi + 1 <= xs.len
  requires forall i in lo..hi: xs[i] <= 10
  ensures forall i in lo..hi + 1: xs[i] <= 10
{ omega }
"#),
        // Theorems, `sorry`, circularity, induction, by_cases, use_lemma
        ("theorem_sorry_rejected_by_default", r#"
theorem fake(x: u64)
  ensures x == x + 1
{ sorry }
"#),
        ("fn_sorry_rejected_by_default", r#"
fn fake_fn(x: u64) -> u64
  ensures result == x + 1
{ x } proof { sorry }
"#),
        ("theorem_circular_self_lemma", r#"
theorem self_circ(x: u64)
  ensures x == 0
{
  use_lemma self_circ(x)
  omega
}
"#),
        ("theorem_forward_mutual_lemma", r#"
theorem a(x: u64)
  ensures x == 0
{
  use_lemma b(x)
  omega
}
theorem b(x: u64)
  ensures x == 0
{
  use_lemma a(x)
  omega
}
"#),
        ("theorem_induction_broken_base", r#"
theorem bad_ind_base(n: usize)
  ensures n >= 1
{
  induction n {
    omega
  } step {
    omega
  }
}
"#),
        ("theorem_induction_broken_step", r#"
theorem bad_ind_step(n: usize)
  ensures n == 0
{
  induction n {
    omega
  } step {
    omega
  }
}
"#),
        ("theorem_by_cases_broken_else", r#"
theorem bad_cases(x: u64)
  ensures x < 10
{
  by_cases x < 10 {
    omega
  } else {
    omega
  }
}
"#),
        ("theorem_use_lemma_unproven_req", r#"
lemma pos_only(x: u64)
  requires x >= 10
  ensures x >= 5
{ omega }

theorem bad_caller(x: u64)
  ensures x >= 5
{
  use_lemma pos_only(x)
  omega
}
"#),
    ];

    for &(name, src) in standalone_mutants {
        tasks.push((name.to_string(), src.to_string(), false));
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(6)
        .min(tasks.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let killed = AtomicUsize::new(0);
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());

    std::thread::scope(|s| {
        for _ in 0..workers {
            let tasks_ref = &tasks;
            let idx_ref = &next_idx;
            let killed_ref = &killed;
            let fail_ref = &failures;
            let cache_ref = &cache_dir;
            s.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= tasks_ref.len() {
                    break;
                }
                let (label, src, use_cache) = &tasks_ref[i];
                let Ok(prog) = parse(src) else {
                    fail_ref.lock().unwrap().push(format!(
                        "[{label}] mutant failed to parse (mutant must be syntactically valid!)"
                    ));
                    continue;
                };
                let cdir = if *use_cache {
                    Some(cache_ref.as_path())
                } else {
                    None
                };
                if is_mutant_killed_single_worker(&prog, cdir) {
                    killed_ref.fetch_add(1, Ordering::Relaxed);
                } else {
                    fail_ref.lock().unwrap().push(format!(
                        "PROVER MUTANT SURVIVED! `{label}` falsely verified!\n--- source ---\n{src}"
                    ));
                }
            });
        }
    });
    let _ = std::fs::remove_dir_all(&cache_dir);

    let failures = failures.into_inner().unwrap();
    assert!(
        failures.is_empty(),
        "Targeted prover mutation failures ({}):\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
    let killed = killed.load(Ordering::Relaxed);
    eprintln!("Targeted prover soundness mutation suite: {killed}/{killed} mutants killed (100%)");
    assert!(killed >= 65, "expected >= 65 targeted mutants, got {killed}");
}

// ============================================================================
// Mechanical AST-level Prover Mutation Engine
// ============================================================================

#[derive(Debug, Clone)]
enum MutKind {
    DropRequires(usize),
    BinOp { site: usize, to: BinOp },
    IntLit { site: usize, to: u128 },
}

fn collect_expr_muts(e: &Expr, site: &mut usize, out: &mut Vec<(String, MutKind)>) {
    match &e.kind {
        ExprKind::Int(k) => {
            let s = *site;
            *site += 1;
            if *k < u128::MAX {
                out.push((format!("int#{s}:{k}->{}", k + 1), MutKind::IntLit { site: s, to: k + 1 }));
            }
            if *k > 0 {
                out.push((format!("int#{s}:{k}->{}", k - 1), MutKind::IntLit { site: s, to: k - 1 }));
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let s = *site;
            *site += 1;
            let alts: &[BinOp] = match op {
                BinOp::Add => &[BinOp::Sub, BinOp::Mul],
                BinOp::Sub => &[BinOp::Add],
                BinOp::Mul => &[BinOp::Add],
                BinOp::Div => &[BinOp::Mul],
                BinOp::Mod => &[BinOp::Div],
                BinOp::Shr => &[BinOp::Shl],
                BinOp::Shl => &[BinOp::Shr],
                BinOp::Lt => &[BinOp::Le, BinOp::Gt],
                BinOp::Le => &[BinOp::Lt, BinOp::Ge],
                BinOp::Gt => &[BinOp::Ge, BinOp::Lt],
                BinOp::Ge => &[BinOp::Gt, BinOp::Le],
                BinOp::Eq => &[BinOp::Ne],
                BinOp::Ne => &[BinOp::Eq],
                _ => &[],
            };
            for &to in alts {
                out.push((format!("bin#{s}:{op:?}->{to:?}"), MutKind::BinOp { site: s, to }));
            }
            collect_expr_muts(lhs, site, out);
            collect_expr_muts(rhs, site, out);
        }
        ExprKind::Not(inner) | ExprKind::Cast { expr: inner, .. } => collect_expr_muts(inner, site, out),
        ExprKind::Field { base, .. } => collect_expr_muts(base, site, out),
        ExprKind::Index { base, index } => {
            collect_expr_muts(base, site, out);
            collect_expr_muts(index, site, out);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            collect_expr_muts(base, site, out);
            collect_expr_muts(lo, site, out);
            collect_expr_muts(hi, site, out);
        }
        ExprKind::Call { args, .. } => {
            for a in args {
                collect_expr_muts(&a.expr, site, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_expr_muts(receiver, site, out);
            for a in args {
                collect_expr_muts(&a.expr, site, out);
            }
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            collect_expr_muts(cond, site, out);
            collect_block_muts(then_blk, site, out);
            if let Some(eb) = else_blk {
                collect_block_muts(eb, site, out);
            }
        }
        ExprKind::Block(blk) => collect_block_muts(blk, site, out),
        _ => {}
    }
}

fn collect_block_muts(blk: &Block, site: &mut usize, out: &mut Vec<(String, MutKind)>) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { init, .. } => collect_expr_muts(init, site, out),
            Stmt::Assign { target, value, .. } => {
                if let LValue::Index { index, .. } | LValue::FieldIndex { index, .. } = target {
                    collect_expr_muts(index, site, out);
                }
                collect_expr_muts(value, site, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_expr_muts(cond, site, out);
                collect_block_muts(body, site, out);
            }
            Stmt::ForRange { lo, hi, body, .. } => {
                collect_expr_muts(lo, site, out);
                collect_expr_muts(hi, site, out);
                collect_block_muts(body, site, out);
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                collect_expr_muts(cond, site, out);
                collect_block_muts(then_blk, site, out);
                if let Some(eb) = else_blk {
                    collect_block_muts(eb, site, out);
                }
            }
            Stmt::Return { value: Some(v), .. } => collect_expr_muts(v, site, out),
            Stmt::Expr { expr, .. } | Stmt::Check { cond: expr, .. } => {
                collect_expr_muts(expr, site, out)
            }
            Stmt::Scope { body, .. } | Stmt::Spawn { body, .. } | Stmt::Provide { body, .. } => {
                collect_block_muts(body, site, out)
            }
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_expr_muts(tail, site, out);
    }
}

fn apply_expr_mut(e: &mut Expr, site: &mut usize, target: &MutKind) {
    match &mut e.kind {
        ExprKind::Int(k) => {
            let s = *site;
            *site += 1;
            if let MutKind::IntLit { site: ts, to, .. } = target {
                if s == *ts {
                    *k = *to;
                }
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let s = *site;
            *site += 1;
            if let MutKind::BinOp { site: ts, to, .. } = target {
                if s == *ts {
                    *op = *to;
                }
            }
            apply_expr_mut(lhs, site, target);
            apply_expr_mut(rhs, site, target);
        }
        ExprKind::Not(inner) | ExprKind::Cast { expr: inner, .. } => apply_expr_mut(inner, site, target),
        ExprKind::Field { base, .. } => apply_expr_mut(base, site, target),
        ExprKind::Index { base, index } => {
            apply_expr_mut(base, site, target);
            apply_expr_mut(index, site, target);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            apply_expr_mut(base, site, target);
            apply_expr_mut(lo, site, target);
            apply_expr_mut(hi, site, target);
        }
        ExprKind::Call { args, .. } => {
            for a in args {
                apply_expr_mut(&mut a.expr, site, target);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            apply_expr_mut(receiver, site, target);
            for a in args {
                apply_expr_mut(&mut a.expr, site, target);
            }
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            apply_expr_mut(cond, site, target);
            apply_block_mut(then_blk, site, target);
            if let Some(eb) = else_blk {
                apply_block_mut(eb, site, target);
            }
        }
        ExprKind::Block(blk) => apply_block_mut(blk, site, target),
        _ => {}
    }
}

fn apply_block_mut(blk: &mut Block, site: &mut usize, target: &MutKind) {
    for stmt in &mut blk.stmts {
        match stmt {
            Stmt::Let { init, .. } => apply_expr_mut(init, site, target),
            Stmt::Assign { target: lv, value, .. } => {
                if let LValue::Index { index, .. } | LValue::FieldIndex { index, .. } = lv {
                    apply_expr_mut(index, site, target);
                }
                apply_expr_mut(value, site, target);
            }
            Stmt::While { cond, body, .. } => {
                apply_expr_mut(cond, site, target);
                apply_block_mut(body, site, target);
            }
            Stmt::ForRange { lo, hi, body, .. } => {
                apply_expr_mut(lo, site, target);
                apply_expr_mut(hi, site, target);
                apply_block_mut(body, site, target);
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                apply_expr_mut(cond, site, target);
                apply_block_mut(then_blk, site, target);
                if let Some(eb) = else_blk {
                    apply_block_mut(eb, site, target);
                }
            }
            Stmt::Return { value: Some(v), .. } => apply_expr_mut(v, site, target),
            Stmt::Expr { expr, .. } | Stmt::Check { cond: expr, .. } => {
                apply_expr_mut(expr, site, target)
            }
            Stmt::Scope { body, .. } | Stmt::Spawn { body, .. } | Stmt::Provide { body, .. } => {
                apply_block_mut(body, site, target)
            }
            _ => {}
        }
    }
    if let Some(tail) = &mut blk.tail {
        apply_expr_mut(tail, site, target);
    }
}

fn mutate_fn(f: &FnDecl, m: &MutKind) -> FnDecl {
    let mut c = f.clone();
    match m {
        MutKind::DropRequires(idx) => {
            c.requires.remove(*idx);
        }
        MutKind::BinOp { .. } | MutKind::IntLit { .. } => {
            let mut site = 0usize;
            apply_block_mut(&mut c.body, &mut site, m);
        }
    }
    c
}

#[test]
#[ignore = "slow: mechanical AST mutation suite across verified files (run with -- --include-ignored)"]
fn prover_mechanical_ast_mutation_suite() {
    let files = [
        "examples/fscan.fl",
        "examples/verified_algorithms.fl",
        "examples/verified_safetensors_validator.fl",
        "examples/verified_binary_search_varint.fl",
    ];

    // Audited, mathematically equivalent mutants (mutations that still genuinely satisfy
    // the function's stated `ensures` contract on EVERY input!). Any survivor NOT listed
    // here fails the test immediately so no prover soundness hole can slip through.
    let known_equivalent: &[&str] = &[
        // Boundary `<` <-> `<=` or `>` <-> `>=` where both branches return the same value at equality:
        "clamp::bin#0:Lt->Le",
        "clamp::bin#1:Gt->Ge",
        "abs_diff::bin#0:Ge->Gt",
        "min3::bin#0:Lt->Le",
        "min3::bin#1:Lt->Le",
        "sat_sub::bin#0:Ge->Gt",
        // `fscan.fl` `count_byte_simd`: tighter SIMD threshold delegates extra bytes to proven scalar tail
        "count_byte_simd::bin#2:Le->Lt",
        "count_byte_simd::int#3:16->17",
        // `ring_next` / `binary_search_mid` / `prime_mod_slot` / `bitmask_word_idx` / `clamped_step`
        // weak-spec range equivalents:
        "ring_next::bin#0:Add->Mul",
        "ring_next::int#1:1->0",
        "ring_next::bin#2:Lt->Gt",
        "binary_search_mid::int#3:2->3",
        "prime_mod_slot::int#1:131071->131070",
        "bitmask_word_idx::int#1:64->65",
        "clamped_step::bin#0:Add->Mul",
        "clamped_step::int#1:1->0",
        // `validate_tensor_byte_size` / `validate_safetensors_table` / `validate_safetensors_disjoint`:
        // Soundness-preserving stricter rejections (returning `0` on MORE inputs still satisfies
        // `(result == 1) => valid`, because returning `0` never falsely accepts an invalid table!)
        // and dead initial value `prev_end = 0 -> 1` (overwritten at `i == 0` before ever read).
        // `bin#0:Lt->Gt` (`dtype_bytes > 1`) returns 0 on >1 (rejecting more, still sound), and
        // `int#1:1->0` (`dtype_bytes < 0`) is equivalent because the subsequent `dtype_bytes != 1 && != 2 && != 4 && != 8` check still rejects 0:
        "validate_tensor_byte_size::bin#0:Lt->Le",
        "validate_tensor_byte_size::bin#0:Lt->Gt",
        "validate_tensor_byte_size::int#1:1->2",
        "validate_tensor_byte_size::int#1:1->0",
        "validate_tensor_byte_size::bin#3:Ne->Eq",
        "validate_tensor_byte_size::int#7:1->2",
        "validate_tensor_byte_size::int#7:1->0",
        "validate_tensor_byte_size::int#9:2->3",
        "validate_tensor_byte_size::int#9:2->1",
        "validate_tensor_byte_size::int#11:4->5",
        "validate_tensor_byte_size::int#11:4->3",
        "validate_tensor_byte_size::int#13:8->7",
        "validate_tensor_byte_size::bin#16:Gt->Ge",
        "validate_tensor_byte_size::bin#17:Ne->Eq",
        "validate_tensor_byte_size::int#21:1->0",
        "validate_safetensors_table::int#0:0->1",
        "validate_safetensors_table::bin#4:Gt->Ge",
        "validate_safetensors_table::bin#4:Gt->Lt",
        "validate_safetensors_table::bin#5:Gt->Ge",
        "validate_safetensors_table::bin#5:Gt->Lt",
        "validate_safetensors_table::bin#7:Gt->Ge",
        "validate_safetensors_table::bin#7:Gt->Lt",
        "validate_safetensors_table::bin#9:Gt->Ge",
        "validate_safetensors_table::bin#9:Gt->Lt",
        "validate_safetensors_table::bin#12:Eq->Ne",
        "validate_safetensors_table::int#13:0->1",
        "validate_safetensors_table::int#17:1->0",
        "validate_safetensors_disjoint::bin#0:Eq->Ne",
        "validate_safetensors_disjoint::int#1:0->1",
        "validate_safetensors_disjoint::int#3:1->0",
        // `binary_search`:
        // - `int#5:1->2`: mutates split point `lo + ((hi - lo) >> 1)` to `lo + ((hi - lo) >> 2)`
        //   (quarter-point search), which still strictly lies in `[lo, hi)` and preserves both
        //   sorted-search soundness/completeness and termination.
        // - `if v <= target` after `if v == target { return mid }` is 100% identical to `if v < target`
        "binary_search::int#5:1->2",
        "binary_search::bin#7:Lt->Le",
    ];
    let equiv_set: std::collections::BTreeSet<&str> = known_equivalent.iter().copied().collect();

    let base_cache_root =
        std::env::temp_dir().join(format!("flint_pm_mech_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_cache_root);
    std::fs::create_dir_all(&base_cache_root).expect("create temp proof cache root");

    let mut file_caches: Vec<PathBuf> = Vec::with_capacity(files.len());
    let mut tasks: Vec<(String, flint_syntax::ast::Program, usize)> = Vec::new();

    for (file_idx, rel) in files.iter().enumerate() {
        let file_cache = base_cache_root.join(format!("file_{file_idx}"));
        std::fs::create_dir_all(&file_cache).expect("create per-file temp proof cache");
        let src = std::fs::read_to_string(repo_root().join(rel)).expect("read verified file");
        let prog = parse(&src).expect("parse verified file");
        // Verify unmodified baseline once 100% cold into this fresh per-file temp cache so
        // unmodified sibling functions are not redundantly re-proved while every mutated fn
        // always re-proves 100% cold from scratch.
        let report = verify_program(&prog, Some(&file_cache))
            .unwrap_or_else(|e| panic!("[{rel}] baseline failed verification: {e:?}"));
        assert!(
            report.records.iter().all(|r| !r.cache_hit),
            "[{rel}] baseline verification must run 100% cold (found unexpected cache hit)"
        );
        file_caches.push(file_cache);

        for (item_idx, item) in prog.items.iter().enumerate() {
            let Item::Fn(f) = item else { continue };
            if f.proof.is_none() || f.attrs.iter().any(|a| a.name == "trusted") {
                continue;
            }
            let mut muts: Vec<(String, MutKind)> = Vec::new();
            for ri in 0..f.requires.len() {
                muts.push((format!("drop_req#{ri}"), MutKind::DropRequires(ri)));
            }
            let mut site = 0usize;
            collect_block_muts(&f.body, &mut site, &mut muts);

            for (desc, kind) in muts {
                let label = format!("{}::{desc}", f.name);
                let mut mprog = prog.clone();
                mprog.items[item_idx] = Item::Fn(mutate_fn(f, &kind));
                tasks.push((label, mprog, file_idx));
            }
        }
    }

    let total = tasks.len();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 14))
        .unwrap_or(6);
    let next_idx = AtomicUsize::new(0);
    let killed = AtomicUsize::new(0);
    let equiv_survivors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let unexpected_survivors: Mutex<Vec<String>> = Mutex::new(Vec::new());

    std::thread::scope(|s| {
        for _ in 0..workers {
            let tasks_ref = &tasks;
            let idx_ref = &next_idx;
            let killed_ref = &killed;
            let equiv_ref = &equiv_survivors;
            let unexp_ref = &unexpected_survivors;
            let equiv_set_ref = &equiv_set;
            let caches_ref = &file_caches;
            s.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= tasks_ref.len() {
                    break;
                }
                let (label, mprog, file_idx) = &tasks_ref[i];
                if is_mutant_killed_single_worker(mprog, Some(caches_ref[*file_idx].as_path())) {
                    killed_ref.fetch_add(1, Ordering::Relaxed);
                } else if equiv_set_ref.contains(label.as_str()) {
                    equiv_ref.lock().unwrap().push(label.clone());
                } else {
                    unexp_ref.lock().unwrap().push(label.clone());
                }
            });
        }
    });
    let _ = std::fs::remove_dir_all(&base_cache_root);

    let killed = killed.load(std::sync::atomic::Ordering::Relaxed);
    let equiv_survivors = equiv_survivors.into_inner().unwrap();
    let mut unexpected_survivors = unexpected_survivors.into_inner().unwrap();
    unexpected_survivors.sort();

    eprintln!(
        "Mechanical AST prover mutation: {killed}/{total} killed, {} audited equivalent survivors, {} unexpected survivors",
        equiv_survivors.len(),
        unexpected_survivors.len()
    );
    assert!(
        total >= 200,
        "expected >= 200 mechanically generated AST mutants across all 4 verified suites, got {total}"
    );
    assert!(
        unexpected_survivors.is_empty(),
        "UNEXPECTED PROVER MUTANT SURVIVORS ({}):\n  {}",
        unexpected_survivors.len(),
        unexpected_survivors.join("\n  ")
    );
}
