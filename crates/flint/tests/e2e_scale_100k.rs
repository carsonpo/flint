//! 100-File, 100k-LOC Compiler-Shaped Multi-Module Scale Gate.
//!
//! Generates a realistic multi-module Flint workspace (25 / 50 / 100 modules, ~1,000 LOC each)
//! imported via qualified imports (`use "./mod_00.fl" as m00`, ...) exercising:
//! - Multi-field `enum` AST nodes + exhaustive `match` expressions
//! - Generic helper structs/functions (`Envelope<T>`) + `Option<T>` / `Result<T, E>` + `?`
//! - `impl` methods, lexical `defer`, `StrBuf` + `fmt` calls, `@embed_bytes`
//! - `FastHashMap<u64, i64>` and `BTreeMap<u64, i64>` stdlib collections
//! - Executable `main` invoking every module and printing an exact combined checksum
//!
//! Measures and validates:
//! 1. Cold full ARM64 Mach-O build at 25k, 50k, and 100k LOC (near-linear scaling + `< 500 ms` target)
//! 2. Warm 1-file incremental ARM64 build at 100k LOC (edit 1 function in 1 module, `< 50 ms` target)
//! 3. Live execution of both cold and warm-rebuilt ARM64 binaries verifying exact checksums
//! 4. Cold Linux x86-64 ELF64 build at 100k LOC (valid ELF64 header + timing report)
//! 5. Incremental cache soundness (0-change hit, interface-change fallback, compile-error rejection)

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

/// Ensures the 25k/50k/100k timing scale gate never competes with sibling tests
/// when invoked with `-- --include-ignored`.
static TIMING_ISOLATION: RwLock<()> = RwLock::new(());

fn timing_solo_guard() -> RwLockWriteGuard<'static, ()> {
    TIMING_ISOLATION.write().unwrap_or_else(|e| e.into_inner())
}

fn non_timing_guard() -> RwLockReadGuard<'static, ()> {
    TIMING_ISOLATION.read().unwrap_or_else(|e| e.into_inner())
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("flint_scale100k_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp workspace dir");
    dir
}

/// Generate one realistic ~1,000-LOC compiler-shaped module (`mod_XX.fl`).
///
/// `tweak_bias` is the constant returned by `incremental_bias(x)` so a 1-line edit
/// in a single module changes the final program checksum by a known exact delta.
fn generate_module_source(
    mod_idx: usize,
    passes_per_mod: usize,
    tweak_bias: i64,
    pub_seed_bonus: i64,
) -> String {
    let mut s = String::with_capacity(32 * 1024);
    let mod_seed = (mod_idx as i64) * 31 + 7 + pub_seed_bonus;

    let _ = writeln!(s, "use \"std/string.fl\"");
    let _ = writeln!(s, "use \"std/collections/fasthashmap.fl\"");
    let _ = writeln!(s, "use \"std/collections/btree.fl\"");
    let _ = writeln!(s);
    let _ = writeln!(s, "pub const MOD_ID: i64 = {mod_idx}");
    let _ = writeln!(s, "pub const MOD_SEED: i64 = {mod_seed}");
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        r#"pub enum IrNode {{
  Const(i64, u32),
  BinOp(u8, i64, i64),
  Call(u32, i64, i64),
  Select(bool, i64, i64),
  Load(u32, u32, i64),
}}

pub enum PassDiag {{
  Clean(i64),
  Warn(u32, i64),
  Fault(u32, i64),
}}

pub struct Envelope<T> {{
  tag: u32,
  payload: T,
  weight: i64,
}}

impl<T> Envelope<T> {{
  pub fn new(tag: u32, payload: T, weight: i64) -> Envelope<T> {{
    Envelope {{ tag: tag, payload: payload, weight: weight }}
  }}

  pub fn reweight(inout self, delta: i64) {{
    self.weight = self.weight + delta
  }}

  pub fn extract(self) -> T {{
    self.payload
  }}
}}

pub fn mix_envelope<T>(e: Envelope<T>, delta: i64) -> Envelope<T> {{
  let mut out = e
  out.reweight(delta)
  out
}}

pub struct PassCtx {{
  mod_id: i64,
  acc: i64,
  ops: u32,
  depth: u32,
}}

impl PassCtx {{
  pub fn new(seed: i64) -> PassCtx {{
    PassCtx {{ mod_id: MOD_ID, acc: seed + MOD_SEED, ops: 0, depth: 1 }}
  }}

  pub fn fold_node(inout self, node: IrNode) -> i64 {{
    let v = eval_node(node)
    self.acc = self.acc + v
    self.ops = self.ops + 1
    v
  }}

  pub fn merge_diag(inout self, d: PassDiag) -> i64 {{
    let delta = match d {{
      PassDiag::Clean(v) => v,
      PassDiag::Warn(code, v) => v + (code as i64),
      PassDiag::Fault(code, v) => v - (code as i64),
    }}
    self.acc = self.acc + delta
    self.depth = self.depth + 1
    delta
  }}

  pub fn finish(self) -> i64 {{
    self.acc + (self.ops as i64) * 3 + (self.depth as i64) * 5 + self.mod_id
  }}
}}

fn eval_node(node: IrNode) -> i64 {{
  match node {{
    IrNode::Const(v, flags) => v + (flags as i64),
    IrNode::BinOp(op, a, b) => {{
      if op == 0 {{
        a + b
      }} else if op == 1 {{
        a - b
      }} else if op == 2 {{
        (a * 3) + (b * 2)
      }} else {{
        (a ^ b) + (op as i64)
      }}
    }}
    IrNode::Call(callee, x, y) => (callee as i64) + x * 2 + y,
    IrNode::Select(cond, t, f) => if cond {{ t + 1 }} else {{ f - 1 }},
    IrNode::Load(base, off, bias) => (base as i64) * 7 + (off as i64) + bias,
  }}
}}

fn opt_scale(v: i64, limit: i64) -> Option<i64> {{
  if v > limit {{
    None
  }} else {{
    Some(v + 3)
  }}
}}

fn checked_step(a: i64, b: i64, tag: u32) -> Result<i64, u32> {{
  if tag == 9999 {{
    return Err(tag)
  }}
  let base = a + b + (tag as i64)
  if let Some(scaled) = opt_scale(base, 100000000) {{
    Ok(scaled)
  }} else {{
    Ok(base)
  }}
}}

fn checked_pipeline(seed: i64, salt: u32) -> Result<i64, u32> with {{ Alloc }} {{
  let mut scratch = Buf<i64>::with_cap(4)
  defer {{ scratch.free() }}
  let s1 = checked_step(seed, MOD_SEED, salt)?
  let s2 = checked_step(s1, (salt as i64) * 2, salt + 1)?
  scratch.push(s1)
  scratch.push(s2)
  let mut sum: i64 = 0
  for i in 0..scratch.len {{
    sum = sum + scratch[i]
  }}
  Ok(sum)
}}

fn format_pass_summary(seed: i64, count: u32) -> i64 with {{ Alloc }} {{
  let mut out = StrBuf::with_cap(64)
  defer {{ out.free() }}
  let mid = MOD_ID
  fmt(inout out, "m{{mid}}:s={{seed}}:n={{count}}")
  let bytes = out.as_slice()
  let mut h: i64 = bytes.len as i64
  for i in 0..bytes.len {{
    h = h + (bytes[i] as i64)
  }}
  h
}}

fn fixture_checksum() -> i64 {{
  let data = @embed_bytes("./fixture.bin")
  let mut sum: i64 = data.len as i64
  for i in 0..data.len {{
    sum = sum + (data[i] as i64)
  }}
  sum
}}

fn symbol_table_pass(seed: i64) -> i64 with {{ Alloc }} {{
  let mut fmap = FastHashMap::<u64, i64>::with_cap(16)
  defer {{ fmap.free() }}
  let mut bmap = BTreeMap::<u64, i64>::new()
  defer {{ bmap.free() }}
  let k0 = (MOD_ID as u64) * 16 + 1
  let k1 = (MOD_ID as u64) * 16 + 2
  let k2 = (MOD_ID as u64) * 16 + 3
  fmap.put(k0, seed + 11)
  fmap.put(k1, seed + 22)
  fmap.put(k2, seed + 33)
  let _ = bmap.put(k0, seed + 101)
  let _ = bmap.put(k1, seed + 202)
  let v0 = fmap.get_or(k0, 0)
  let v1 = fmap.get_or(k2, 0)
  let v2 = if let Some(x) = bmap.get(k1) {{ x }} else {{ 0 }}
  v0 + v1 + v2 + (fmap.len() as i64) + (bmap.len() as i64)
}}

fn incremental_bias(x: i64) -> i64 {{
  x + {tweak_bias}
}}
"#
    );

    // Emit `passes_per_mod` compiler-shaped passes (~31 LOC each) so total module LOC >= 1,000.
    for p in 0..passes_per_mod {
        let p_id = p as i64;
        let op_code = (p % 4) as u8;
        let tag_a = (mod_idx * 37 + p * 13 + 1) as u32;
        let tag_b = (mod_idx * 19 + p * 29 + 3) as u32;
        let cond_str = if (mod_idx + p) % 2 == 0 { "true" } else { "false" };
        let _ = writeln!(
            s,
            r#"fn compiler_pass_{p:02}(inout ctx: PassCtx, input: i64) -> Result<i64, u32> {{
  let n0 = IrNode::Const(input + {p_id}, {tag_a})
  let n1 = IrNode::BinOp({op_code}, input + {p_id}, MOD_SEED + {p_id})
  let n2 = IrNode::Call({tag_b}, input, {p_id} + 5)
  let n3 = IrNode::Select({cond_str}, input + 9, input - 4)
  let n4 = IrNode::Load({tag_a}, {tag_b}, {p_id})
  let v0 = ctx.fold_node(n0)
  let v1 = ctx.fold_node(n1)
  let v2 = ctx.fold_node(n2)
  let v3 = ctx.fold_node(n3)
  let v4 = ctx.fold_node(n4)
  let env0 = Envelope::<i64>::new({tag_a}, v0 + v1, {p_id} + 1)
  let env1 = mix_envelope::<i64>(env0, v2 - v3)
  let folded = env1.extract() + env1.weight + v4
  let step = checked_step(folded, {p_id}, {tag_a})?
  let diag = if (step & 1) == 0 {{
    PassDiag::Clean(step)
  }} else if (step & 3) == 1 {{
    PassDiag::Warn({tag_b}, step)
  }} else {{
    PassDiag::Fault({tag_a}, step)
  }}
  let d = ctx.merge_diag(diag)
  let out = match opt_scale(d, 50000000) {{
    Some(val) => val + (env1.tag as i64),
    None => d - (env1.tag as i64),
  }}
  Ok(out)
}}
"#
        );
    }

    let _ = writeln!(s, "pub fn run_module(seed: i64) -> i64 with {{ Alloc }} {{");
    let _ = writeln!(s, "  let mut ctx = PassCtx::new(seed)");
    let _ = writeln!(s, "  let mut total: i64 = fixture_checksum()");
    let _ = writeln!(s, "  total = total + symbol_table_pass(seed)");
    let _ = writeln!(s, "  total = total + format_pass_summary(seed, {passes_per_mod})");
    let _ = writeln!(s, "  if let Ok(p) = checked_pipeline(seed, 7) {{");
    let _ = writeln!(s, "    total = total + p");
    let _ = writeln!(s, "  }}");
    for p in 0..passes_per_mod {
        let _ = writeln!(
            s,
            "  if let Ok(v) = compiler_pass_{p:02}(inout ctx, seed + {p}) {{ total = total + v }}"
        );
    }
    let _ = writeln!(s, "  total = total + ctx.finish()");
    let _ = writeln!(s, "  incremental_bias(total)");
    let _ = writeln!(s, "}}");

    s
}

struct GeneratedWorkspace {
    dir: PathBuf,
    entry: PathBuf,
    total_loc: usize,
    total_files: usize,
}

fn generate_workspace(tag: &str, num_modules: usize, passes_per_mod: usize) -> GeneratedWorkspace {
    let dir = unique_tmp_dir(tag);
    // Small binary fixture embedded via `@embed_bytes` in every module.
    let fixture: [u8; 16] = [
        0x46, 0x4C, 0x49, 0x4E, 0x54, 0x01, 0x02, 0x03, 0x10, 0x20, 0x30, 0x40, 0x55, 0xAA, 0x7E,
        0x09,
    ];
    std::fs::write(dir.join("fixture.bin"), fixture).expect("write fixture.bin");

    let mut total_loc = 0usize;
    for m in 0..num_modules {
        let src = generate_module_source(m, passes_per_mod, 17, 0);
        total_loc += src.lines().count();
        std::fs::write(dir.join(format!("mod_{m:02}.fl")), src).expect("write module");
    }

    let mut main_src = String::with_capacity(16 * 1024);
    let _ = writeln!(main_src, "use \"std/string.fl\"");
    let _ = writeln!(main_src, "use \"std/io.fl\"");
    for m in 0..num_modules {
        let _ = writeln!(main_src, "use \"./mod_{m:02}.fl\" as m{m:02}");
    }
    let _ = writeln!(main_src);
    let _ = writeln!(main_src, "fn main() -> u64 {{");
    let _ = writeln!(main_src, "  provide {{ Alloc, Fs, Ffi }} {{");
    let _ = writeln!(main_src, "    let mut checksum: i64 = 0");
    for m in 0..num_modules {
        let _ = writeln!(
            main_src,
            "    checksum = checksum + m{m:02}::run_module({}) + m{m:02}::MOD_SEED",
            (m as i64) * 13 + 5
        );
    }
    let _ = writeln!(main_src, "    let mut out = StrBuf::with_cap(64)");
    let _ = writeln!(main_src, "    defer {{ out.free() }}");
    let _ = writeln!(main_src, "    fmt_ln(inout out, \"CHECKSUM={{checksum}}\")");
    let _ = writeln!(main_src, "    let _ = stdout_write_all(out.as_slice())");
    let _ = writeln!(main_src, "    if checksum == 0 {{ return 1 }}");
    let _ = writeln!(main_src, "    0");
    let _ = writeln!(main_src, "  }}");
    let _ = writeln!(main_src, "}}");

    total_loc += main_src.lines().count();
    let entry = dir.join("main.fl");
    std::fs::write(&entry, main_src).expect("write main.fl");

    GeneratedWorkspace {
        dir,
        entry,
        total_loc,
        total_files: num_modules + 1,
    }
}

fn run_flint_build(
    entry: &Path,
    out_bin: &Path,
    extra_args: &[&str],
) -> (Duration, String) {
    let t0 = Instant::now();
    let out = Command::new(flint_bin())
        .env("FLINT_STD", repo_root().join("std"))
        .arg("build")
        .arg(entry)
        .arg("-o")
        .arg(out_bin)
        .arg("--timings")
        .args(extra_args)
        .output()
        .expect("invoke flint build");
    let elapsed = t0.elapsed();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "flint build failed (exit {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    (elapsed, stdout)
}

/// Extract the `proof: <X.XXX> ms` phase duration from `flint build --timings` stdout.
fn parse_proof_phase_ms(stdout: &str) -> Option<f64> {
    for line in stdout.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("proof:") {
            let num = rest.split_whitespace().next()?;
            return num.parse::<f64>().ok();
        }
    }
    None
}

fn parse_checksum(bin_path: &Path) -> i64 {
    let out = Command::new(bin_path)
        .output()
        .expect("execute built ARM64 binary");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "built binary exited with {:?}:\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    let line = stdout
        .lines()
        .find(|l| l.starts_with("CHECKSUM="))
        .unwrap_or_else(|| panic!("expected CHECKSUM=... in stdout, got:\n{stdout}"));
    line.trim_start_matches("CHECKSUM=")
        .trim()
        .parse::<i64>()
        .unwrap_or_else(|e| panic!("invalid checksum `{line}`: {e}"))
}

#[test]
#[ignore = "slow: 25k/50k/100k LoC multi-module scale gate (run with -- --include-ignored)"]
fn scale_gate_25k_50k_100k_cold_warm_and_x86_64() {
    let _solo = timing_solo_guard();
    // Warm up dyld/page-cache on the freshly built `flint` binary so 25k measurement isn't skewed.
    let _ = Command::new(flint_bin()).arg("--help").output();

    // 26 passes per module => ~1,000+ LOC per module (~100,014 LOC across 101 files).
    let passes_per_mod = 26usize;

    // 1. Scaling curve: 25k, 50k, 100k LOC cold ARM64 builds
    let mut cold_times: Vec<(usize, usize, Duration)> = Vec::new();
    let mut cold_100k_proof_ms: f64 = 0.0;
    let mut ws100: Option<GeneratedWorkspace> = None;
    let mut cold_100k_checksum: i64 = 0;

    for num_mods in [25usize, 50, 100] {
        let ws = generate_workspace(&format!("m{num_mods}"), num_mods, passes_per_mod);
        let out_bin = ws.dir.join(format!("app_{num_mods}"));
        let (elapsed, timing_out) = run_flint_build(&ws.entry, &out_bin, &[]);
        let ms = elapsed.as_secs_f64() * 1000.0;
        let loc_per_sec = (ws.total_loc as f64) / elapsed.as_secs_f64();
        eprintln!(
            "\n=== COLD ARM64 ({} files, {} LOC): {:.2} ms ({:.0} LOC/s) ===\n{}",
            ws.total_files, ws.total_loc, ms, loc_per_sec, timing_out
        );
        assert!(
            timing_out.contains("unsafe blocks: 0"),
            "expected 0 unsafe blocks in scale workload:\n{timing_out}"
        );

        let csum = parse_checksum(&out_bin);
        assert_ne!(csum, 0, "checksum must be non-zero");

        cold_times.push((num_mods, ws.total_loc, elapsed));
        if num_mods == 100 {
            cold_100k_proof_ms = parse_proof_phase_ms(&timing_out)
                .unwrap_or_else(|| panic!("missing `proof:` timing line in stdout:\n{timing_out}"));
            cold_100k_checksum = csum;
            ws100 = Some(ws);
        } else {
            let _ = std::fs::remove_dir_all(&ws.dir);
        }
    }

    let ws100 = ws100.expect("100-module workspace");
    assert!(
        ws100.total_loc >= 100_000,
        "expected >= 100,000 LOC, got {}",
        ws100.total_loc
    );

    // Near-linear scaling check: 100k / 25k should stay well under quadratic (16x) — guardrail < 6.0x.
    let t25_ms = cold_times[0].2.as_secs_f64() * 1000.0;
    let t50_ms = cold_times[1].2.as_secs_f64() * 1000.0;
    let t100_ms = cold_times[2].2.as_secs_f64() * 1000.0;
    let ratio_100_to_25 = t100_ms / t25_ms.max(1.0);
    let ratio_100_to_50 = t100_ms / t50_ms.max(1.0);
    eprintln!(
        "Scaling summary: 25k={t25_ms:.1} ms, 50k={t50_ms:.1} ms, 100k={t100_ms:.1} ms (100k/25k={ratio_100_to_25:.2}x, 100k/50k={ratio_100_to_50:.2}x)"
    );
    assert!(
        ratio_100_to_25 < 6.0,
        "non-linear cold build scaling detected: 25k={t25_ms:.1} ms vs 100k={t100_ms:.1} ms ({ratio_100_to_25:.2}x)"
    );

    // 2. Warm 1-file incremental rebuild at 100k LOC (modify 1 function in mod_50.fl only!)
    let edit_delta: i64 = 10_000;
    let mod50_path = ws100.dir.join("mod_50.fl");
    let updated_mod50 = generate_module_source(50, passes_per_mod, 17 + edit_delta, 0);
    std::fs::write(&mod50_path, updated_mod50).expect("update mod_50.fl");

    let warm_bin = ws100.dir.join("app_100");
    let (warm_elapsed, warm_out) = run_flint_build(&ws100.entry, &warm_bin, &[]);
    let warm_ms = warm_elapsed.as_secs_f64() * 1000.0;
    eprintln!(
        "\n=== WARM 1-FILE INCREMENTAL ARM64 ({} LOC): {:.2} ms ===\n{}",
        ws100.total_loc, warm_ms, warm_out
    );
    assert!(
        warm_out.contains("[incremental: 1 module]"),
        "expected incremental 1-module fast path:\n{warm_out}"
    );

    let warm_checksum = parse_checksum(&warm_bin);
    assert_eq!(
        warm_checksum,
        cold_100k_checksum + edit_delta,
        "warm incremental binary checksum mismatch: cold={cold_100k_checksum}, warm={warm_checksum}, expected delta={edit_delta}"
    );

    // 2b. Zero-change rebuild right after warm incremental build should hit cache immediately.
    let (noop_elapsed, noop_out) = run_flint_build(&ws100.entry, &warm_bin, &[]);
    eprintln!(
        "\n=== NO-CHANGE CACHED ARM64 ({} LOC): {:.2} ms ===\n{}",
        ws100.total_loc,
        noop_elapsed.as_secs_f64() * 1000.0,
        noop_out
    );
    assert!(
        noop_out.contains("[cached]"),
        "expected no-change cache hit:\n{noop_out}"
    );
    assert_eq!(parse_checksum(&warm_bin), cold_100k_checksum + edit_delta);

    // 3. Cold Linux x86-64 ELF64 build at 100k LOC
    let x64_elf = ws100.dir.join("app_100_x64.elf");
    let (x64_elapsed, x64_out) = run_flint_build(
        &ws100.entry,
        &x64_elf,
        &["--target", "x86_64-linux", "--no-cache"],
    );
    let x64_ms = x64_elapsed.as_secs_f64() * 1000.0;
    let x64_loc_s = (ws100.total_loc as f64) / x64_elapsed.as_secs_f64();
    eprintln!(
        "\n=== COLD x86-64 ELF64 ({} files, {} LOC): {:.2} ms ({:.0} LOC/s) ===\n{}",
        ws100.total_files, ws100.total_loc, x64_ms, x64_loc_s, x64_out
    );

    let elf_bytes = std::fs::read(&x64_elf).expect("read x86_64 ELF64");
    assert!(elf_bytes.len() > 64, "ELF64 binary too small");
    assert_eq!(&elf_bytes[0..4], b"\x7FELF", "invalid ELF magic");
    assert_eq!(elf_bytes[4], 2, "expected ELF64");
    assert_eq!(
        u16::from_le_bytes([elf_bytes[18], elf_bytes[19]]),
        62,
        "expected EM_X86_64"
    );

    let x64_proof_ms = parse_proof_phase_ms(&x64_out)
        .unwrap_or_else(|| panic!("missing `proof:` timing line in x86-64 stdout:\n{x64_out}"));

    // Release-mode CI regression guardrails (generous headroom for shared CI runners while catching regressions).
    if !cfg!(debug_assertions) {
        assert!(
            cold_100k_proof_ms < 1_000.0,
            "100k-LOC ARM64 proof-phase regression: {cold_100k_proof_ms:.2} ms (guardrail < 1000 ms for 5 verified fns)"
        );
        assert!(
            x64_proof_ms < 1_000.0,
            "100k-LOC x86-64 proof-phase regression: {x64_proof_ms:.2} ms (guardrail < 1000 ms for 5 verified fns)"
        );
        assert!(
            t100_ms < 2_000.0,
            "100k-LOC cold ARM64 regression: {t100_ms:.1} ms (guardrail < 2000 ms, target < 500 ms)"
        );
        assert!(
            warm_ms < 1_000.0,
            "100k-LOC warm incremental ARM64 regression: {warm_ms:.1} ms (guardrail < 1000 ms, target < 50 ms)"
        );
        assert!(
            x64_ms < 2_000.0,
            "100k-LOC cold x86-64 regression: {x64_ms:.1} ms (guardrail < 2000 ms)"
        );
    }

    let _ = std::fs::remove_dir_all(&ws100.dir);
}

#[test]
fn incremental_arm64_cache_soundness_interface_change_and_error_rejection() {
    let _shared = non_timing_guard();
    // 8 modules (~8k LOC, >= 64 fns) exercises the incremental cache fast-path & fallbacks quickly.
    let ws = generate_workspace("inc_sound", 8, 26);
    let out_bin = ws.dir.join("app_sound");
    let (_, cold_out) = run_flint_build(&ws.entry, &out_bin, &[]);
    assert!(cold_out.contains("unsafe blocks: 0"));
    let c0 = parse_checksum(&out_bin);

    // 1. Private body edit -> hits incremental fast-path and updates checksum exactly.
    let mod3 = ws.dir.join("mod_03.fl");
    std::fs::write(&mod3, generate_module_source(3, 26, 17 + 777, 0)).unwrap();
    let (_, inc_out) = run_flint_build(&ws.entry, &out_bin, &[]);
    assert!(
        inc_out.contains("[incremental: 1 module]"),
        "expected incremental hit on private body edit:\n{inc_out}"
    );
    let c1 = parse_checksum(&out_bin);
    assert_eq!(c1, c0 + 777);

    // 2. Public `const MOD_SEED` change (used by `main.fl`!) -> interface hash changes -> full rebuild!
    std::fs::write(&mod3, generate_module_source(3, 26, 17 + 777, 500)).unwrap();
    let (_, iface_out) = run_flint_build(&ws.entry, &out_bin, &[]);
    assert!(
        !iface_out.contains("[incremental: 1 module]"),
        "expected full rebuild fallback when `pub const MOD_SEED` changed:\n{iface_out}"
    );
    let c2 = parse_checksum(&out_bin);
    assert_ne!(c2, c1, "checksum must reflect updated `pub const MOD_SEED`");

    // 3. Introducing a type error in `mod_03.fl` must fail compilation cleanly (never serve stale cache).
    let broken = format!(
        "{}\nfn broken_fn() -> i64 {{ \"not_an_i64\" }}\n",
        generate_module_source(3, 26, 17 + 777, 500)
    );
    std::fs::write(&mod3, broken).unwrap();
    let bad_out = Command::new(flint_bin())
        .env("FLINT_STD", repo_root().join("std"))
        .args(["build", ws.entry.to_str().unwrap(), "-o", out_bin.to_str().unwrap()])
        .output()
        .expect("run flint build on broken module");
    assert!(
        !bad_out.status.success(),
        "expected build failure when type error introduced in cached module"
    );

    let _ = std::fs::remove_dir_all(&ws.dir);
}
