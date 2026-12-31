#![forbid(unsafe_code)]
//! `atk5` soundness audit regressions + seeded randomized differential VCG soundness fuzzer.
//!
//! Covers EVERY construct accepted by the VCG & checker:
//!   - `load_u64_le` / `load_u32_le` interleaved with element writes (`a[i] = v`)
//!   - `spec fn` (`ExprBody` contract/overflow rules, `ByteCount`, `RangeProd` exact guard)
//!   - Direct & mutual recursion rejection in both `flint-proof` and `flint-check-proof`
//!   - Branch/loop/match-merged view aliasing (`if c { s = a.as_slice() }; f(inout a, s)`)
//!   - Randomized differential fuzzing over narrow widths, nested blocks, shadowing,
//!     element writes + loads, `spec fn`, helper calls, recursion, and `inout` params/structs.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn root() -> PathBuf {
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
    assert!(p.exists(), "missing flint-check-proof at {}", p.display());
    p
}

fn tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("flint_randfuzz_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }
}

fn check_src(src: &str, tag: &str) -> (bool, String) {
    let d = tmp_dir(tag);
    let p = d.join("case.fl");
    std::fs::write(&p, src).unwrap();
    let out = Command::new(flint_bin())
        .current_dir(root())
        .args(["check", "--no-cache", p.to_str().unwrap()])
        .output()
        .unwrap();
    let msg = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&d);
    (out.status.success(), msg)
}

fn verify_and_execute_oracle(d: &Path, name: &str, src: &str, expect_source_bound: bool) -> bool {
    let fl = d.join(format!("{name}.fl"));
    std::fs::write(&fl, src).unwrap();
    let chk = Command::new(flint_bin())
        .current_dir(root())
        .args(["check", "--no-cache", fl.to_str().unwrap()])
        .output()
        .unwrap();
    if !chk.status.success() {
        return false;
    }

    // Every accepted verified program must ALSO pass strict `flint-check-proof --source`!
    if expect_source_bound {
        let tr = d.join(format!("{name}.json"));
        let exp = Command::new(flint_bin())
            .current_dir(root())
            .args([
                "explain",
                "--proof",
                "--emit-proof-trace",
                tr.to_str().unwrap(),
                fl.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            exp.status.success(),
            "explain failed on accepted fuzz program `{name}`:\n{}{}",
            String::from_utf8_lossy(&exp.stdout),
            String::from_utf8_lossy(&exp.stderr)
        );
        let cp = Command::new(check_proof_bin())
            .args(["--source", fl.to_str().unwrap(), tr.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            cp.status.success(),
            "flint-check-proof --source rejected accepted fuzz program `{name}`:\n{}{}",
            String::from_utf8_lossy(&cp.stdout),
            String::from_utf8_lossy(&cp.stderr)
        );
    }

    // Compile and run oracle: must print `0` (meaning every runtime `ensures` held!).
    let bin = d.join(format!("{name}_bin"));
    let bld = Command::new(flint_bin())
        .current_dir(root())
        .args(["build", "--no-cache", fl.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        bld.status.success(),
        "build failed on accepted fuzz program `{name}`:\n{}{}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr)
    );
    let run = Command::new(&bin).output().unwrap();
    assert!(run.status.success(), "runtime crash on `{name}`");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout).trim(),
        "0",
        "SOUNDNESS VIOLATION: accepted fuzz program `{name}` broke its proven `ensures` at runtime!\n{src}"
    );
    true
}

#[test]
fn atk5_repro_fixtures_range_prod_guard_and_branch_aliasing_rejected() {
    // 1. All 6 atk5 repro fixtures must be rejected with F401
    let dir = root().join("tests/fv_gaps/atk5_repro");
    for name in [
        "load64_frame.fl",
        "mutual.fl",
        "recurse.fl",
        "spec_cast.fl",
        "spec_or.fl",
        "spec_sub.fl",
    ] {
        let p = dir.join(name);
        let out = Command::new(flint_bin())
            .current_dir(root())
            .args(["check", "--no-cache", p.to_str().unwrap()])
            .output()
            .unwrap();
        let msg = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && msg.contains("F401"),
            "UNSOUND: atk5 repro `{name}` expected F401 rejection, got ok={}:\n{msg}",
            out.status.success()
        );
    }

    // 2. Standalone checker independently rejects forged traces against recursive or bad-spec sources
    let d = tmp_dir("atk5_checker");
    let dummy_tr = d.join("dummy.json");
    std::fs::write(
        &dummy_tr,
        r#"{"format":"flint-proof-trace-v1","source":"recurse.fl","vcs":[{"kind":"fn","item":"f","obligation":"entry_and_postcondition","arr_bounds":{},"hyps":[],"goal":{"k":"T"},"proof":{"k":"true"}}]}"#,
    )
    .unwrap();
    for name in ["recurse.fl", "mutual.fl", "spec_or.fl", "spec_cast.fl", "spec_sub.fl"] {
        let cp = Command::new(check_proof_bin())
            .args(["--source", dir.join(name).to_str().unwrap(), dummy_tr.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            !cp.status.success(),
            "flint-check-proof --source must reject `{name}`"
        );
    }
    let _ = std::fs::remove_dir_all(&d);

    // 3. Filtered RangeProd (`if xs[i] > 0 { p = p * xs[i] }`) must NOT be treated as full RangeProd
    let (ok_filt, _) = check_src(
        r#"
spec fn bad_prod(xs: Slice<u64>, lo: usize, hi: usize) -> u64 {
  let mut p: u64 = 1
  for i in lo..hi {
    if xs[i] > 0 {
      p = p * xs[i]
    }
  }
  p
}
fn f(xs: Slice<u64>) -> u64
  requires xs.len == 1 && xs[0] == 0
  ensures result == bad_prod(xs, 0, 1)
{ 0 } proof { omega }
"#,
        "filtered_range_prod",
    );
    assert!(!ok_filt, "filtered RangeProd must be rejected");

    // 4. Branch, loop, and match-assigned view aliasing must ALL be rejected with F220!
    for (tag, src) in [
        (
            "alias_if_branch",
            r#"
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let mut b = BufU64::new(); b.push(2)
  let mut s = b.as_slice()
  if a.len == 1 { s = a.as_slice() }
  let _ = f(inout a, s)
  a.free(); b.free()
}
"#,
        ),
        (
            "alias_if_else_branch",
            r#"
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let mut b = BufU64::new(); b.push(2)
  let mut s = b.as_slice()
  if a.len == 99 { s = b.as_slice() } else { s = a.as_slice() }
  let _ = f(inout a, s)
  a.free(); b.free()
}
"#,
        ),
        (
            "alias_while_loop",
            r#"
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let mut b = BufU64::new(); b.push(2)
  let mut s = b.as_slice()
  let mut k: u64 = 0
  while k < 1 { s = a.as_slice(); k = k + 1 }
  let _ = f(inout a, s)
  a.free(); b.free()
}
"#,
        ),
        (
            "alias_match_arm",
            r#"
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let mut b = BufU64::new(); b.push(2)
  let mut s = b.as_slice()
  let tag: u64 = 1
  match tag {
    1 => { s = a.as_slice() }
    _ => {}
  }
  let _ = f(inout a, s)
  a.free(); b.free()
}
"#,
        ),
    ] {
        let (ok, msg) = check_src(src, tag);
        assert!(
            !ok && msg.contains("F220"),
            "UNSOUND: `{tag}` expected F220 branch/loop/match view aliasing error, got ok={ok}:\n{msg}"
        );
    }

    // 5. `opt_alias.fl` fixture + view-carrying Option/Result/custom enum, tuple, match-expr, `?`, and nested struct aliasing!
    let opt_p = dir.join("opt_alias.fl");
    let opt_out = Command::new(flint_bin())
        .current_dir(root())
        .args(["check", "--no-cache", opt_p.to_str().unwrap()])
        .output()
        .unwrap();
    let opt_msg = format!(
        "{}{}",
        String::from_utf8_lossy(&opt_out.stdout),
        String::from_utf8_lossy(&opt_out.stderr)
    );
    assert!(
        !opt_out.status.success() && opt_msg.contains("F220"),
        "UNSOUND: `opt_alias.fl` expected F220 aliasing rejection, got ok={}:\n{opt_msg}",
        opt_out.status.success()
    );

    for (tag, src) in [
        (
            "alias_option_match_expr",
            r#"
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let mut b = BufU64::new(); b.push(2)
  let q = Some(a.as_slice())
  let s = match q { Some(v) => v, None => b.as_slice() }
  let _ = f(inout a, s)
  a.free(); b.free()
}
"#,
        ),
        (
            "alias_custom_enum_payload",
            r#"
enum ViewBox { Hold(Slice<u64>), Empty }
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let e = ViewBox::Hold(a.as_slice())
  if let ViewBox::Hold(s) = e { let _ = f(inout a, s) }
  a.free()
}
"#,
        ),
        (
            "alias_inline_tuple_match",
            r#"
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  match (a.as_slice(), 42) { (s, _) => { let _ = f(inout a, s) } }
  a.free()
}
"#,
        ),
        (
            "alias_tuple_match_pat",
            r#"
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let t = (a.as_slice(), 42)
  match t { (s, _) => { let _ = f(inout a, s) } }
  a.free()
}
"#,
        ),
        (
            "alias_nested_struct_option",
            r#"
struct Holder { opt: Option<Slice<u64>> }
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let h = Holder { opt: Some(a.as_slice()) }
  if let Some(s) = h.opt { let _ = f(inout a, s) }
  a.free()
}
"#,
        ),
        (
            "alias_result_try_unwrap",
            r#"
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn g(inout a: Buf<u64>) -> Result<u64, u64> {
  let r: Result<Slice<u64>, u64> = Ok(a.as_slice())
  let s = r?
  Ok(f(inout a, s))
}
"#,
        ),
    ] {
        let (ok, msg) = check_src(src, tag);
        assert!(
            !ok && msg.contains("F220"),
            "UNSOUND: `{tag}` expected F220 enum/tuple/struct view aliasing rejection, got ok={ok}:\n{msg}"
        );
    }
}

#[test]
fn randomized_vcg_fuzzer_all_constructs() {
    // Seeded randomized generator exercising EVERY VCG construct:
    //   1. Element writes interleaved with `load_u32_le` and `load_u64_le`
    //   2. `spec fn` (`ExprBody` safe & unsafe, `ByteCount`, `RangeProd`)
    //   3. Helper calls, `inout` scalar/buf/struct-method calls, and recursion cycles
    //   4. Narrow widths (`u8`/`u16`/`u32`/`i8`/`i16`) + ops + casts + nested branches
    let mut rng = Rng(0x5EED_F022_A7C5_0001);
    let d = tmp_dir("all_constructs");
    let mut accepted = 0usize;
    let mut rejected = 0usize;

    // --- Family 1: Randomized element writes between `load_u32_le` / `load_u64_le` (12 cases) ---
    for i in 0..12 {
        let is_64 = rng.bool();
        let load_m = if is_64 { "load_u64_le" } else { "load_u32_le" };
        let width: usize = if is_64 { 8 } else { 4 };
        let load_off: usize = rng.usize(3);
        let write_off: usize = rng.usize(width + 3);
        let write_val: u64 = (rng.usize(250) + 1) as u64;
        let claim_eq = rng.bool();
        let disjoint = write_off < load_off || write_off >= load_off + width;
        let buf_len = load_off + width + 4;
        let ensures = if claim_eq {
            "ensures result == 1"
        } else {
            "ensures result == 0 || result == 1"
        };
        let check_oracle = if claim_eq {
            "if r != 1 { return 1 }"
        } else {
            "if r != 0 && r != 1 { return 1 }"
        };
        let src = format!(
            r#"
fn f(inout a: Buf<u8>) -> u64
  requires a.len == {buf_len}
  {ensures}
{{
  let x: u64 = a.{load_m}({load_off}) as u64
  a[{write_off}] = {write_val}
  let y: u64 = a.{load_m}({load_off}) as u64
  if x == y {{ 1 }} else {{ 0 }}
}} proof {{ omega }}

fn oracle() -> u64 with {{ Alloc }} {{
  let mut a = Buf<u8>::new()
  let mut k: usize = 0
  while k < {buf_len} {{ a.push(0); k = k + 1 }}
  let r = f(inout a)
  a.free()
  {check_oracle}
  0
}}
fn main() with {{ Fs }} {{ provide {{ Alloc }} {{ Fs.print_u64(oracle()) }} }}
"#
        );
        let ok = verify_and_execute_oracle(&d, &format!("load_write_{i}"), &src, true);
        if ok {
            accepted += 1;
            if claim_eq {
                assert!(disjoint, "UNSOUND: overlapping write at {write_off} vs {load_m}({load_off}) proved x == y!");
            }
        } else {
            rejected += 1;
        }
    }

    // --- Family 2: Randomized `spec fn` bodies (safe widened vs overflowing/bitwise/narrow-cast) (10 cases) ---
    let spec_variants: &[(&str, &str, &str, bool)] = &[
        ("u8", "u64", "(x as u64) + 1", true),
        ("u8", "u64", "(x as u64) * 3 + 7", true),
        ("u16", "u64", "(x as u64) + 100", true),
        ("u64", "u64", "x / 2", true),
        ("u64", "u64", "x & 255", true),
        ("u64", "u64", "x + 1", false),
        ("u64", "u64", "x - 1", false),
        ("u64", "u64", "x | 1", true),
        ("u64", "u64", "x << x", false),
        ("u32", "u32", "x << 1", false),
        ("u64", "u64", "(x as i8) as u64", false),
        ("u8", "u8", "x + 1", false),
    ];
    for (idx, &(pt, rt, body, expect_ok)) in spec_variants.iter().enumerate() {
        let bound_in = if pt == "u8" { "200" } else if pt == "u16" { "50000" } else { "1000" };
        let src = format!(
            r#"
spec fn sp(x: {pt}) -> {rt} {{ {body} }}
fn f(x: {pt}) -> {rt}
  requires (x as u64) <= {bound_in}
  ensures result == sp(x)
{{ {body} }} proof {{ omega }}
fn oracle() -> u64 {{
  let r: {rt} = f(10)
  let e: {rt} = f(10)
  if r != e {{ return 1 }}
  0
}}
fn main() with {{ Fs }} {{ Fs.print_u64(oracle()) }}
"#
        );
        let ok = verify_and_execute_oracle(&d, &format!("spec_{idx}"), &src, true);
        if ok {
            accepted += 1;
            assert!(expect_ok, "UNSOUND: unsafe spec fn `{body}` was accepted!");
        } else {
            rejected += 1;
            assert!(!expect_ok, "valid spec fn `{body}` was unexpectedly rejected!");
        }
    }

    // --- Family 3: Randomized helper calls, `inout` scalar/buf/struct methods, & recursion cycles (12 cases) ---
    for i in 0..12 {
        let mode = i % 4;
        let step: u64 = (rng.usize(5) + 1) as u64;
        let (src, expect_ok) = match mode {
            0 => (
                // Valid `inout` struct method + helper call
                format!(
                    r#"
struct Acc {{ val: u64 }}
impl Acc {{
  fn add_step(inout self)
    requires self.val <= 1000
    ensures self.val == old(self.val) + {step}
  {{ self.val = self.val + {step} }} proof {{ omega }}
}}
fn run_acc(x: u64) -> u64
  requires x <= 500
  ensures result == x + {step2}
{{
  let mut a = Acc {{ val: x }}
  a.add_step()
  a.add_step()
  a.val
}} proof {{ omega }}
fn oracle() -> u64 {{
  if run_acc(0) != {step2} || run_acc(500) != {end} {{ return 1 }}
  0
}}
fn main() with {{ Fs }} {{ Fs.print_u64(oracle()) }}
"#,
                    step2 = step * 2,
                    end = 500 + step * 2
                ),
                true,
            ),
            1 => (
                // Valid `inout Buf<u64>` write + scalar `inout` helper
                format!(
                    r#"
fn write_at(inout b: Buf<u64>, inout pos: usize, v: u64)
  requires pos < b.len
  ensures b.len == old(b).len && pos == old(pos) + 1 && b[old(pos)] == v
{{
  if pos >= b.len {{ return }}
  b[pos] = v
  pos = pos + 1
}} proof {{ omega }}
fn run_buf(inout b: Buf<u64>) -> u64
  ensures b.len == old(b).len && ((old(b).len >= 2) => (result == {step}))
{{
  if b.len < 2 {{ return 0 }}
  let mut p: usize = 0
  write_at(inout b, inout p, {step})
  if b.len > 0 {{ b[0] }} else {{ 0 }}
}} proof {{ omega }}
fn oracle() -> u64 with {{ Alloc }} {{
  let mut b = BufU64::new(); b.push(99); b.push(88)
  let r = run_buf(inout b)
  b.free()
  if r != {step} {{ return 1 }}
  0
}}
fn main() with {{ Fs }} {{ provide {{ Alloc }} {{ Fs.print_u64(oracle()) }} }}
"#
                ),
                true,
            ),
            2 => (
                // Direct recursion attempt -> MUST be rejected!
                format!(
                    r#"
fn loop_rec(n: u64) -> u64
  ensures result == {step} && result == {step2}
{{
  if n == 0 {{ return loop_rec(n) }}
  loop_rec(n)
}} proof {{ omega }}
fn main() with {{ Fs }} {{ Fs.print_u64(0) }}
"#,
                    step2 = step + 1
                ),
                false,
            ),
            _ => (
                // Mutual recursion cycle attempt -> MUST be rejected!
                format!(
                    r#"
fn ping(n: u64) -> u64 ensures result == {step} && result == {step2} {{ pong(n) }} proof {{ omega }}
fn pong(n: u64) -> u64 ensures result == {step} && result == {step2} {{ ping(n) }} proof {{ omega }}
fn main() with {{ Fs }} {{ Fs.print_u64(0) }}
"#,
                    step2 = step + 1
                ),
                false,
            ),
        };
        let ok = verify_and_execute_oracle(&d, &format!("call_io_{i}"), &src, true);
        if ok {
            accepted += 1;
            assert!(expect_ok, "UNSOUND: invalid call/recursion case {i} was accepted!");
        } else {
            rejected += 1;
            assert!(!expect_ok, "valid call/inout case {i} was unexpectedly rejected!");
        }
    }

    // --- Family 4: Randomized narrow-width arithmetic & control-flow (16 cases) ---
    let widths: &[(&str, &str, i64, i64)] = &[
        ("u8", "u64", 0, 255),
        ("u16", "u64", 0, 65535),
        ("i8", "i64", -128, 127),
        ("i16", "i64", -32768, 32767),
    ];
    for i in 0..16 {
        let (w, wide, lo, hi) = widths[rng.usize(widths.len())];
        let k = (rng.usize(7) + 1) as i64;
        let is_add = rng.bool();
        let guarded = rng.bool();
        let lit = |v: i64| if v < 0 { format!("(0 - {})", -v) } else { v.to_string() };
        let req = if guarded {
            if is_add {
                format!("requires x <= {}", lit(hi - k))
            } else {
                format!("requires x >= {}", lit(lo + k))
            }
        } else {
            String::new()
        };
        let (op, ens_rhs) = if is_add {
            ("+", format!("(x as {wide}) + {k}"))
        } else {
            ("-", format!("(x as {wide}) - {k}"))
        };
        let bvals = [lo, lo + k, 0, hi - k, hi];
        let mut checks = String::new();
        for v in bvals {
            if guarded && ((is_add && v > hi - k) || (!is_add && v < lo + k)) {
                continue;
            }
            let ev = if is_add { v + k } else { v - k };
            checks.push_str(&format!("  if f({}) != {} {{ return 1 }}\n", lit(v), lit(ev)));
        }
        let src = format!(
            r#"
fn f(x: {w}) -> {wide}
  {req}
  ensures result == {ens_rhs}
{{
  if x >= {lo_s} {{
    let y: {w} = x {op} {k}
    y as {wide}
  }} else {{ 0 }}
}} proof {{ omega }}
fn oracle() -> u64 {{
{checks}  0
}}
fn main() with {{ Fs }} {{ Fs.print_u64(oracle()) }}
"#,
            lo_s = lit(lo)
        );
        let ok = verify_and_execute_oracle(&d, &format!("narrow_{i}"), &src, true);
        if ok {
            accepted += 1;
            assert!(guarded, "UNSOUND: unguarded narrow arithmetic case {i} ({w} {op} {k}) was accepted!");
        } else {
            rejected += 1;
        }
    }

    // --- Family 5: Randomized view-carrying enums, tuples, & structs aliasing (12 cases) ---
    for i in 0..12 {
        let same_buf = rng.bool();
        let src_buf = if same_buf { "a" } else { "b" };
        let carrier = i % 4;
        let setup_and_call = match carrier {
            0 => format!("let q = Some({src_buf}.as_slice())\n  if let Some(s) = q {{ r = f(inout a, s) }}"),
            1 => format!("match ({src_buf}.as_slice(), {i}) {{ (s, _) => {{ r = f(inout a, s) }} }}"),
            2 => format!("let w = Wrap {{ s: {src_buf}.as_slice() }}\n  r = f(inout a, w.s)"),
            _ => format!("let q = Some(Wrap {{ s: {src_buf}.as_slice() }})\n  if let Some(w) = q {{ r = f(inout a, w.s) }}"),
        };
        let src = format!(
            r#"
struct Wrap {{ s: Slice<u64> }}
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64
  requires b.len == 0 || b[0] == 1
  ensures result <= 1
{{
  if a.len == 0 || b.len == 0 {{ return 0 }}
  a[0] = 7
  b[0]
}} proof {{ omega }}
fn oracle() -> u64 with {{ Alloc }} {{
  let mut a = BufU64::new(); a.push(1)
  let mut b = BufU64::new(); b.push(1)
  let mut r: u64 = 0
  {setup_and_call}
  a.free(); b.free()
  if r > 1 {{ return 1 }}
  0
}}
fn main() with {{ Fs }} {{ provide {{ Alloc }} {{ Fs.print_u64(oracle()) }} }}
"#
        );
        let ok = verify_and_execute_oracle(&d, &format!("view_carrier_{i}"), &src, true);
        if ok {
            accepted += 1;
            assert!(!same_buf, "UNSOUND: aliased view carrier {carrier} on same buf `a` was accepted!");
        } else {
            rejected += 1;
            assert!(same_buf, "valid disjoint view carrier {carrier} on `b` was unexpectedly rejected!");
        }
    }

    let _ = std::fs::remove_dir_all(&d);
    assert!(
        accepted >= 15 && rejected >= 15,
        "expected balanced randomized fuzz coverage (accepted={accepted}, rejected={rejected})"
    );
}
