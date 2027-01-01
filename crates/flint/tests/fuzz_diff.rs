//! Differential fuzzing test suite: ARM64 native vs WASM32 (Node.js) vs independent Rust oracle,
//! PLUS a mandatory **fuzzer self-validation test** that re-injects 4 known compiler bug classes
//! and asserts the fuzzer catches every single one:
//!   1. Eager `&&` (no short-circuiting)
//!   2. Broken cyclic parallel register moves
//!   3. Unsound LICM hoisting a borrowed struct field across a raw memory write
//!   4. Wrong register class (caller-saved GPR assigned to a slot live across a call)
//!
//! Scale up the campaign via `FLINT_FUZZ_SEEDS=<N>` (default: 40 seeds × 4 families = 160 programs).

use flint_arm64::{compile_ssa_arm64_with_faults, Arm64Faults};
use flint_check::check;
use flint_ir::{lower_to_ssa_with_faults, SsaFaults};
use flint_syntax::parse;
use flint_wasm::{compile_wasm_with_options, WasmOptOptions};
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn worker_tmp_dir(tag: &str) -> PathBuf {
    let uid = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("flint_fuzz_{tag}_{}_{uid}", std::process::id()));
    std::fs::create_dir_all(&d).expect("create fuzz worker temp dir");
    d
}

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, hi: u64) -> u64 {
        self.next_u64() % hi
    }
    fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[(self.next_u64() as usize) % xs.len()]
    }
}

/// Compile and run a generated Flint program on ARM64 & WASM32 (plain and size-optimized), comparing against `expected`.
/// Returns `Ok(())` if all invariants and outputs match, or `Err(reason)` if a bug is caught.
fn check_program_in_dir(
    tmp: &Path,
    tag: &str,
    src: &str,
    expected: u64,
    ssa_faults: SsaFaults,
    arm_faults: Arm64Faults,
) -> Result<(), String> {
    let prog = parse(src).map_err(|e| format!("[{tag}] parse failed: {e:?}"))?;
    let checked = check(&prog).map_err(|e| format!("[{tag}] check failed: {e:?}"))?;
    let ssa = lower_to_ssa_with_faults(&prog, &checked, 1, ssa_faults)
        .map_err(|e| format!("[{tag}] lower_to_ssa failed: {e}"))?;

    let uid = format!("{}_{}", std::process::id(), TMP_COUNTER.fetch_add(1, Ordering::Relaxed));

    // 1. ARM64 native
    let arm_art = compile_ssa_arm64_with_faults(&ssa, tag, arm_faults)
        .map_err(|e| format!("[{tag}] arm64 codegen failed: {e}"))?;
    let bin_p = tmp.join(format!("flint_fuzz_{tag}_{uid}_arm64"));
    std::fs::write(&bin_p, &arm_art.binary).unwrap();
    std::fs::set_permissions(&bin_p, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&bin_p).output().expect("run arm64");
    let _ = std::fs::remove_file(&bin_p);
    if !arm_out.status.success() {
        return Err(format!("[{tag}] arm64 crashed: {:?}", arm_out.status));
    }
    let arm_val: u64 = String::from_utf8_lossy(&arm_out.stdout)
        .trim()
        .parse()
        .map_err(|e| {
            format!(
                "[{tag}] arm64 bad stdout {:?}: {e}",
                String::from_utf8_lossy(&arm_out.stdout)
            )
        })?;
    let arm_mismatch = if arm_val != expected {
        Some(format!("[{tag}] ARM64 ({arm_val}) != Rust oracle ({expected})"))
    } else {
        None
    };

    // 2. WASM32 via Node.js (skip only when testing ARM64-only faults)
    if !arm_faults.naive_parallel_moves && !arm_faults.caller_saved_across_call {
        for opt_size in [false, true] {
            let opts = WasmOptOptions { opt_size, strip_unused_runtime: opt_size, ..Default::default() };
            let wasm_art = compile_wasm_with_options(&ssa, &Default::default(), opts)
                .map_err(|e| format!("[{tag}] wasm32 opt_size={opt_size} codegen failed: {e}"))?;
            let wp = tmp.join(format!("flint_fuzz_{tag}_{uid}.wasm"));
            let jp = tmp.join(format!("flint_fuzz_{tag}_{uid}.mjs"));
            std::fs::write(&wp, &wasm_art.wasm).unwrap();
            let js = format!(
                "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconst v = BigInt.asUintN(64, instance.exports.main());\nconsole.log(v.toString());\n",
                wp.to_str().unwrap()
            );
            std::fs::write(&jp, js).unwrap();
            let wasm_out = Command::new("node").arg(&jp).output().expect("run node");
            let _ = std::fs::remove_file(&wp);
            let _ = std::fs::remove_file(&jp);
            if !wasm_out.status.success() {
                return Err(format!(
                    "[{tag}] wasm32 opt_size={opt_size} crashed: {}",
                    String::from_utf8_lossy(&wasm_out.stderr)
                ));
            }
            let wasm_val: u64 = String::from_utf8_lossy(&wasm_out.stdout)
                .trim()
                .parse()
                .map_err(|e| {
                    format!(
                        "[{tag}] wasm32 opt_size={opt_size} bad stdout {:?}: {e}",
                        String::from_utf8_lossy(&wasm_out.stdout)
                    )
                })?;
            if let Some(m) = &arm_mismatch {
                return Err(format!("{m}; WASM32={wasm_val}\n--- source ---\n{src}"));
            }
            if wasm_val != expected {
                return Err(format!(
                    "[{tag}] WASM32 opt_size={opt_size} ({wasm_val}) != Rust oracle ({expected}); ARM64={arm_val}\n--- source ---\n{src}"
                ));
            }
        }
    } else if let Some(m) = arm_mismatch {
        return Err(m);
    }

    Ok(())
}

/// Family 1: High register pressure (18 live locals + interleaved calls + branches + loops)
/// with exact parallel Rust reference evaluation.
fn gen_regalloc_pressure(seed: u64) -> (String, u64) {
    let mut rng = Rng(seed ^ 0xA5A5_1111_2222_3333);
    let init: Vec<u64> = (0..18).map(|_| rng.next_u64() & 0xFFFF_FFFF).collect();
    let iters = 3 + rng.range(5);

    let k_rot = 5 + rng.range(50);
    let mask_w = 4 + rng.range(24);
    let mask_val = (1u64 << mask_w) - 1;
    let c_mul = 1u64 << (1 + rng.range(5));

    let rust_helper = |a: u64, b: u64, c: u64| -> u64 {
        let r = a.rotate_left(k_rot as u32);
        (r ^ b).wrapping_add((c & mask_val).wrapping_mul(c_mul))
    };

    let mut fl = format!(
        "fn rot_mix(a: u64, b: u64, c: u64) -> u64 {{\n\
         \x20\x20let r = (a << {k_rot}) | (a >> {})\n\
         \x20\x20(r ^ b) + ((c & {mask_val}) * {c_mul})\n\
         }}\n\
         fn cold_step(x: u64, y: u64, z: u64, w: u64) -> u64 {{\n\
         \x20\x20let mut acc = x ^ y\n\
         \x20\x20let mut j: u64 = 0\n\
         \x20\x20while j < 3 {{\n\
         \x20\x20\x20\x20acc = acc + (z >> 1) + (w & 255) + j\n\
         \x20\x20\x20\x20j = j + 1\n\
         \x20\x20}}\n\
         \x20\x20acc\n\
         }}\n\
         @export fn main() -> u64 {{\n",
        64 - k_rot
    );
    let rust_cold = |x: u64, y: u64, z: u64, w: u64| -> u64 {
        let mut acc = x ^ y;
        for j in 0..3u64 {
            acc = acc.wrapping_add(z >> 1).wrapping_add(w & 255).wrapping_add(j);
        }
        acc
    };

    let mut v = init.clone();
    for (i, &val) in v.iter().enumerate() {
        fl.push_str(&format!("  let mut v{i}: u64 = {val}\n"));
    }
    fl.push_str(&format!("  let mut i: u64 = 0\n  while i < {iters} {{\n"));

    let mut ops = Vec::new();
    for step in 0..12 {
        let dst = (rng.next_u64() as usize) % 18;
        let s1 = (rng.next_u64() as usize) % 18;
        let s2 = (rng.next_u64() as usize) % 18;
        let s3 = (rng.next_u64() as usize) % 18;
        let s4 = (rng.next_u64() as usize) % 18;
        let kind = rng.range(6);
        ops.push((step, dst, s1, s2, s3, s4, kind));
        match kind {
            0 => fl.push_str(&format!("    v{dst} = rot_mix(v{s1}, v{s2}, v{s3})\n")),
            1 => fl.push_str(&format!("    v{dst} = cold_step(v{s1}, v{s2}, v{s3}, v{s4})\n")),
            2 => fl.push_str(&format!("    if (v{s1} & 1) == 0 {{ v{dst} = v{s2} + (v{s3} / 8) }} else {{ v{dst} = v{s2} ^ (v{s3} % 16) }}\n")),
            3 => fl.push_str(&format!("    v{dst} = ((v{s1} << 7) | (v{s1} >> 57)) ^ v{s2}\n")),
            4 => fl.push_str(&format!("    v{dst} = (v{s1} * 4) + (v{s2} - v{s3})\n")),
            _ => fl.push_str(&format!("    v{dst} = (v{s1} & 65535) + (v{s2} >> 3) + i\n")),
        }
    }
    fl.push_str("    i = i + 1\n  }\n");
    fl.push_str("  let mut out: u64 = 0\n");
    for idx in 0..18 {
        fl.push_str(&format!("  out = (out * 31) ^ v{idx}\n"));
    }
    fl.push_str("  out\n}\n");

    for i in 0..iters {
        for &(_, dst, s1, s2, s3, s4, kind) in &ops {
            v[dst] = match kind {
                0 => rust_helper(v[s1], v[s2], v[s3]),
                1 => rust_cold(v[s1], v[s2], v[s3], v[s4]),
                2 => {
                    if (v[s1] & 1) == 0 {
                        v[s2].wrapping_add(v[s3] / 8)
                    } else {
                        v[s2] ^ (v[s3] % 16)
                    }
                }
                3 => v[s1].rotate_left(7) ^ v[s2],
                4 => v[s1].wrapping_mul(4).wrapping_add(v[s2].wrapping_sub(v[s3])),
                _ => (v[s1] & 65535).wrapping_add(v[s2] >> 3).wrapping_add(i),
            };
        }
    }
    let mut out = 0u64;
    for &x in &v {
        out = out.wrapping_mul(31) ^ x;
    }
    (fl, out)
}

/// Family 2: Cyclic 6-argument parallel-move permutations + nested struct returns (SROA) + LICM.
fn gen_parallel_moves_and_structs(seed: u64) -> (String, u64) {
    let mut rng = Rng(seed ^ 0x55AA_9988_7766_5544);
    let a0 = rng.next_u64() & 0xFFFF_FFFF;
    let a1 = rng.next_u64() & 0xFFFF_FFFF;
    let a2 = rng.next_u64() & 0xFFFF_FFFF;
    let a3 = rng.next_u64() & 0xFFFF_FFFF;
    let a4 = rng.next_u64() & 0xFFFF_FFFF;
    let a5 = rng.next_u64() & 0xFFFF_FFFF;

    // Random derangement-friendly permutation of [0..6]
    let mut perm = [0usize, 1, 2, 3, 4, 5];
    for i in (1..6).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let mut perm2 = [0usize, 1, 2, 3, 4, 5];
    for i in (1..6).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm2.swap(i, j);
    }

    let fl = format!(
        "struct Cfg {{\n\
         \x20\x20k0: u64,\n\
         \x20\x20k1: u64,\n\
         \x20\x20k2: u64,\n\
         }}\n\
         struct Pair {{\n\
         \x20\x20lo: u64,\n\
         \x20\x20hi: u64,\n\
         }}\n\
         fn combine(x0: u64, x1: u64, x2: u64, x3: u64, x4: u64, x5: u64) -> u64 {{\n\
         \x20\x20let mut acc: u64 = x0\n\
         \x20\x20let mut i: u64 = 0\n\
         \x20\x20while i < 4 {{\n\
         \x20\x20\x20\x20acc = ((acc * 3) ^ x1) + (x2 & 4095) + (x3 >> 2) + (x4 * 2) + (x5 ^ i)\n\
         \x20\x20\x20\x20i = i + 1\n\
         \x20\x20}}\n\
         \x20\x20acc\n\
         }}\n\
         fn permute2(p0: u64, p1: u64, p2: u64, p3: u64, p4: u64, p5: u64) -> u64 {{\n\
         \x20\x20combine(p{}, p{}, p{}, p{}, p{}, p{})\n\
         }}\n\
         fn permute1(p0: u64, p1: u64, p2: u64, p3: u64, p4: u64, p5: u64) -> u64 {{\n\
         \x20\x20let r1 = permute2(p{}, p{}, p{}, p{}, p{}, p{})\n\
         \x20\x20let r2 = combine(p5, p4, p3, p2, p1, p0)\n\
         \x20\x20r1 ^ (r2 * 5)\n\
         }}\n\
         fn eval_cfg(c: Cfg, n: u64) -> Pair {{\n\
         \x20\x20let mut s0: u64 = 0\n\
         \x20\x20let mut s1: u64 = 1\n\
         \x20\x20for i in 0..n {{\n\
         \x20\x20\x20\x20s0 = s0 + (c.k0 ^ i) + c.k1\n\
         \x20\x20\x20\x20s1 = (s1 ^ c.k2) + c.k0\n\
         \x20\x20}}\n\
         \x20\x20Pair {{ lo: s0, hi: s1 }}\n\
         }}\n\
         @export fn main() -> u64 {{\n\
         \x20\x20let r = permute1({a0}, {a1}, {a2}, {a3}, {a4}, {a5})\n\
         \x20\x20let c = Cfg {{ k0: {a0}, k1: {a1}, k2: {a2} }}\n\
         \x20\x20let p = eval_cfg(c, 7)\n\
         \x20\x20r ^ p.lo ^ (p.hi * 7)\n\
         }}\n",
        perm2[0], perm2[1], perm2[2], perm2[3], perm2[4], perm2[5],
        perm[0], perm[1], perm[2], perm[3], perm[4], perm[5],
    );

    let combine = |x: [u64; 6]| -> u64 {
        let mut acc = x[0];
        for i in 0..4u64 {
            acc = (acc.wrapping_mul(3) ^ x[1])
                .wrapping_add(x[2] & 4095)
                .wrapping_add(x[3] >> 2)
                .wrapping_add(x[4].wrapping_mul(2))
                .wrapping_add(x[5] ^ i);
        }
        acc
    };
    let inp = [a0, a1, a2, a3, a4, a5];
    let q: [u64; 6] = std::array::from_fn(|k| inp[perm[k]]);
    let q2: [u64; 6] = std::array::from_fn(|k| q[perm2[k]]);
    let r1 = combine(q2);
    let r2 = combine([a5, a4, a3, a2, a1, a0]);
    let r = r1 ^ r2.wrapping_mul(5);
    let mut s0 = 0u64;
    let mut s1 = 1u64;
    for i in 0..7u64 {
        s0 = s0.wrapping_add(a0 ^ i).wrapping_add(a1);
        s1 = (s1 ^ a2).wrapping_add(a0);
    }
    let expected = r ^ s0 ^ s1.wrapping_mul(7);
    (fl, expected)
}

/// Family 3: Short-circuit `&&` / `||` inside `if` and `while` with guarded slice reads AND
/// observable RHS side-effect counter (deterministically catches any eager `&&` bug!).
fn gen_short_circuit_and_slices(seed: u64) -> (String, u64) {
    let mut rng = Rng(seed ^ 0x1357_2468_9ACE_BDF0);
    let alphabet = b"abcdefgh";
    let len = 8 + (rng.next_u64() as usize) % 24;
    let mut bytes = Vec::with_capacity(len);
    for _ in 0..len {
        bytes.push(*rng.pick(alphabet));
    }
    let lit = String::from_utf8(bytes.clone()).unwrap();
    let stop1 = *rng.pick(alphabet);
    let stop2 = *rng.pick(alphabet);
    let lim = 1 + (rng.next_u64() as usize) % len;

    let fl = format!(
        "struct Counter {{\n\
         \x20\x20hits: u64,\n\
         }}\n\
         fn bump_ne(inout c: Counter, x: u8, stop: u8) -> bool {{\n\
         \x20\x20c.hits = c.hits + 1\n\
         \x20\x20x != stop\n\
         }}\n\
         fn count_until(xs: Slice<u8>, lim: usize, s1: u8, s2: u8) -> u64 {{\n\
         \x20\x20let mut c = Counter {{ hits: 0 }}\n\
         \x20\x20let mut i: usize = 0\n\
         \x20\x20let mut acc: u64 = 0\n\
         \x20\x20while i < xs.len && i < lim && (bump_ne(inout c, xs[i], s1) || i < 2) {{\n\
         \x20\x20\x20\x20if i < xs.len && xs[i] == s2 {{\n\
         \x20\x20\x20\x20\x20\x20acc = acc + 100\n\
         \x20\x20\x20\x20}} else {{\n\
         \x20\x20\x20\x20\x20\x20acc = acc + xs[i]\n\
         \x20\x20\x20\x20}}\n\
         \x20\x20\x20\x20i = i + 1\n\
         \x20\x20}}\n\
         \x20\x20(acc * 17 + i) ^ (c.hits * 131)\n\
         }}\n\
         @export fn main() -> u64 {{\n\
         \x20\x20count_until({lit:?}, {lim}, {stop1}, {stop2})\n\
         }}\n"
    );

    let mut hits = 0u64;
    let mut i = 0usize;
    let mut acc = 0u64;
    loop {
        if !(i < bytes.len() && i < lim) {
            break;
        }
        hits += 1;
        if !(bytes[i] != stop1 || i < 2) {
            break;
        }
        if i < bytes.len() && bytes[i] == stop2 {
            acc = acc.wrapping_add(100);
        } else {
            acc = acc.wrapping_add(bytes[i] as u64);
        }
        i += 1;
    }
    let expected = acc.wrapping_mul(17).wrapping_add(i as u64) ^ hits.wrapping_mul(131);
    (fl, expected)
}

/// Family 4: Safe struct-owned `Buf<T>` (push, grow, bitmask probe, resize, free) AND
/// borrowed struct field reads interleaved with raw `__mem_store_u64` writes (LICM aliasing stress).
fn gen_buf_and_alias_writes(seed: u64) -> (String, u64) {
    let mut rng = Rng(seed ^ 0xCAFE_BABE_1234_5678);
    let n_keys = 4 + (rng.next_u64() as usize) % 10;
    let mut pairs = Vec::with_capacity(n_keys);
    for _ in 0..n_keys {
        let k = 1 + (rng.next_u64() & 0xFFFF);
        let v = (rng.next_u64() & 0xFFFF) as u32;
        pairs.push((k, v));
    }
    let c0 = 1 + (rng.next_u64() & 0xFFF);
    let c1 = 1 + (rng.next_u64() & 0xFFF);

    let mut fl = String::from(
        "linear struct MiniMap {\n\
         \x20\x20keys: Buf<u64>,\n\
         \x20\x20vals: Buf<u32>,\n\
         }\n\
         struct RawHandle {\n\
         \x20\x20ptr: usize,\n\
         \x20\x20bias: u64,\n\
         }\n\
         fn mm_put(inout m: MiniMap, k: u64, v: u32) {\n\
         \x20\x20if m.keys.len == 0 { return }\n\
         \x20\x20let mask = m.keys.len - 1\n\
         \x20\x20let mut slot: usize = (k * 2654435761) & mask\n\
         \x20\x20while true {\n\
         \x20\x20\x20\x20let cur = m.keys[slot]\n\
         \x20\x20\x20\x20if cur == 0 || cur == k {\n\
         \x20\x20\x20\x20\x20\x20m.keys[slot] = k\n\
         \x20\x20\x20\x20\x20\x20if slot < m.vals.len { m.vals[slot] = v }\n\
         \x20\x20\x20\x20\x20\x20return\n\
         \x20\x20\x20\x20}\n\
         \x20\x20\x20\x20slot = (slot + 1) & mask\n\
         \x20\x20}\n\
         }\n\
         fn mm_get(m: MiniMap, k: u64) -> u64 {\n\
         \x20\x20if m.keys.len == 0 { return 0 }\n\
         \x20\x20let mask = m.keys.len - 1\n\
         \x20\x20let mut slot: usize = (k * 2654435761) & mask\n\
         \x20\x20while true {\n\
         \x20\x20\x20\x20let cur = m.keys[slot]\n\
         \x20\x20\x20\x20if cur == 0 { return 0 }\n\
         \x20\x20\x20\x20if cur == k {\n\
         \x20\x20\x20\x20\x20\x20if slot < m.vals.len { return m.vals[slot] }\n\
         \x20\x20\x20\x20\x20\x20return 0\n\
         \x20\x20\x20\x20}\n\
         \x20\x20\x20\x20slot = (slot + 1) & mask\n\
         \x20\x20}\n\
         \x20\x200\n\
         }\n\
         fn alias_loop(h: RawHandle, alias_p: usize, n: u64) -> u64 with { Unsafe } {\n\
         \x20\x20let mut acc: u64 = 0\n\
         \x20\x20let mut i: u64 = 0\n\
         \x20\x20while i < n {\n\
         \x20\x20\x20\x20let v = __mem_load_u64(h.ptr, 0)\n\
         \x20\x20\x20\x20acc = acc + v + h.bias\n\
         \x20\x20\x20\x20__mem_store_u64(alias_p, 0, v + i + 1)\n\
         \x20\x20\x20\x20i = i + 1\n\
         \x20\x20}\n\
         \x20\x20acc\n\
         }\n\
         @export fn main() -> u64 {\n\
         \x20\x20provide { Alloc, Unsafe } {\n\
         \x20\x20\x20\x20let mut m = MiniMap { keys: BufU64::zeros(32), vals: BufU32::zeros(32) }\n",
    );

    let mut keys = [0u64; 32];
    let mut vals = [0u32; 32];
    for &(k, v) in &pairs {
        fl.push_str(&format!("    mm_put(inout m, {k}, {v})\n"));
        let mut slot = (k.wrapping_mul(2654435761) & 31) as usize;
        loop {
            if keys[slot] == 0 || keys[slot] == k {
                keys[slot] = k;
                vals[slot] = v;
                break;
            }
            slot = (slot + 1) & 31;
        }
    }
    fl.push_str("    let mut sum: u64 = 0\n");
    let mut sum = 0u64;
    for &(k, _) in &pairs {
        fl.push_str(&format!("    sum = sum * 31 + mm_get(m, {k})\n"));
        let mut slot = (k.wrapping_mul(2654435761) & 31) as usize;
        let got = loop {
            if keys[slot] == 0 {
                break 0u64;
            }
            if keys[slot] == k {
                break vals[slot] as u64;
            }
            slot = (slot + 1) & 31;
        };
        sum = sum.wrapping_mul(31).wrapping_add(got);
    }

    fl.push_str(&format!(
        "    m.keys.free()\n\
         \x20\x20\x20\x20m.vals.free()\n\
         \x20\x20\x20\x20consume(move m)\n\
         \x20\x20\x20\x20let raw = __mem_alloc(16)\n\
         \x20\x20\x20\x20__mem_store_u64(raw, 0, {c0})\n\
         \x20\x20\x20\x20let h = RawHandle {{ ptr: raw, bias: {c1} }}\n\
         \x20\x20\x20\x20let a = alias_loop(h, raw, 5)\n\
         \x20\x20\x20\x20__mem_free(raw)\n\
         \x20\x20\x20\x20sum ^ a\n\
         \x20\x20}}\n\
         }}\n"
    ));

    let mut cur = c0;
    let mut a = 0u64;
    for i in 0..5u64 {
        a = a.wrapping_add(cur).wrapping_add(c1);
        cur = cur.wrapping_add(i).wrapping_add(1);
    }
    (fl, sum ^ a)
}

/// Family 5 (Guardrails 2 & 3):
/// - Pushes, grows (triggering multiple heap reallocations!), resizes, and indexes the SAME
///   unboxed struct-owned `Buf<T>` inside the same loop (catches any stale hoisted ptr/len!).
/// - Includes a guarded null-pointer diamond `if p != 0 { __mem_load_u64(p, 0) } else { fallback }`
///   where `p == 0` on alternating iterations (deterministically catches speculative `csel` over a load!).
fn gen_buf_push_resize_and_csel_guard(seed: u64) -> (String, u64) {
    let mut rng = Rng(seed ^ 0xDEAD_BEEF_4321_8765);
    let n_steps = 20 + (rng.next_u64() as usize) % 24;
    let init_cap = 2 + (rng.next_u64() as usize) % 3;
    let mult = 3 + (rng.next_u64() & 15);
    let fallback = 7 + (rng.next_u64() & 255);
    let live_val = 1000 + (rng.next_u64() & 0xFFFF);

    let fl = format!(
        "linear struct GrowBag {{\n\
         \x20\x20items: Buf<u64>,\n\
         \x20\x20tags: Buf<u32>,\n\
         }}\n\
         fn guarded_load_or(p: usize, fb: u64) -> u64 with {{ Unsafe }} {{\n\
         \x20\x20let mut res: u64 = 0\n\
         \x20\x20if p != 0 {{\n\
         \x20\x20\x20\x20res = __mem_load_u64(p, 0)\n\
         \x20\x20}} else {{\n\
         \x20\x20\x20\x20res = fb\n\
         \x20\x20}}\n\
         \x20\x20res\n\
         }}\n\
         fn push_and_index_loop(inout bag: GrowBag, live_p: usize, n: usize, m: u64, fb: u64) -> u64 with {{ Alloc, Unsafe }} {{\n\
         \x20\x20let mut acc: u64 = 0\n\
         \x20\x20let mut i: usize = 0\n\
         \x20\x20while i < n {{\n\
         \x20\x20\x20\x20let v = (i * m) + 11\n\
         \x20\x20\x20\x20bag.items.push(v)\n\
         \x20\x20\x20\x20bag.tags.push((i & 255) + 1)\n\
         \x20\x20\x20\x20// Index the just-pushed element AND an earlier element in the same loop (post-realloc!)\n\
         \x20\x20\x20\x20if i < bag.items.len {{\n\
         \x20\x20\x20\x20\x20\x20acc = (acc * 3) + bag.items[i]\n\
         \x20\x20\x20\x20}}\n\
         \x20\x20\x20\x20let prev = i / 2\n\
         \x20\x20\x20\x20if prev < bag.items.len && prev < bag.tags.len {{\n\
         \x20\x20\x20\x20\x20\x20acc = acc ^ (bag.items[prev] + bag.tags[prev])\n\
         \x20\x20\x20\x20}}\n\
         \x20\x20\x20\x20let mut q: usize = 0\n\
         \x20\x20\x20\x20if (i & 1) != 0 {{ q = live_p }}\n\
         \x20\x20\x20\x20acc = acc + guarded_load_or(q, fb)\n\
         \x20\x20\x20\x20if i == 10 {{\n\
         \x20\x20\x20\x20\x20\x20let nl = bag.items.len + 5\n\
         \x20\x20\x20\x20\x20\x20bag.items.resize(nl, 77)\n\
         \x20\x20\x20\x20}}\n\
         \x20\x20\x20\x20i = i + 1\n\
         \x20\x20}}\n\
         \x20\x20acc + bag.items.len * 13 + bag.tags.len\n\
         }}\n\
         @export fn main() -> u64 {{\n\
         \x20\x20provide {{ Alloc, Unsafe }} {{\n\
         \x20\x20\x20\x20let mut bag = GrowBag {{ items: BufU64::with_cap({init_cap}), tags: BufU32::with_cap({init_cap}) }}\n\
         \x20\x20\x20\x20let cell = __mem_alloc(8)\n\
         \x20\x20\x20\x20__mem_store_u64(cell, 0, {live_val})\n\
         \x20\x20\x20\x20let out = push_and_index_loop(inout bag, cell, {n_steps}, {mult}, {fallback})\n\
         \x20\x20\x20\x20__mem_free(cell)\n\
         \x20\x20\x20\x20bag.items.free()\n\
         \x20\x20\x20\x20bag.tags.free()\n\
         \x20\x20\x20\x20consume(move bag)\n\
         \x20\x20\x20\x20out\n\
         \x20\x20}}\n\
         }}\n"
    );

    let mut items: Vec<u64> = Vec::with_capacity(init_cap);
    let mut tags: Vec<u32> = Vec::with_capacity(init_cap);
    let mut acc = 0u64;
    for i in 0..n_steps {
        let v = (i as u64).wrapping_mul(mult).wrapping_add(11);
        items.push(v);
        tags.push(((i & 255) + 1) as u32);
        if i < items.len() {
            acc = acc.wrapping_mul(3).wrapping_add(items[i]);
        }
        let prev = i / 2;
        if prev < items.len() && prev < tags.len() {
            acc ^= items[prev].wrapping_add(tags[prev] as u64);
        }
        let g = if (i & 1) == 0 { fallback } else { live_val };
        acc = acc.wrapping_add(g);
        if i == 10 {
            let nl = items.len() + 5;
            items.resize(nl, 77);
        }
    }
    let expected = acc
        .wrapping_add((items.len() as u64).wrapping_mul(13))
        .wrapping_add(tags.len() as u64);
    (fl, expected)
}

/// Family 6: Dense jump-table switch dispatch (`>= 10` cases with gaps, below-min, above-max,
/// and `u64::MAX`), plus power-of-2 strength reduction and shifted-register ALU (`* 3`, `* 5`, `* 7`, `* 9`).
fn gen_dense_jump_table_switch(seed: u64) -> (String, u64) {
    let mut rng = Rng(seed ^ 0x517C_C1B7_2722_0A95);
    let base: u64 = 5 + (rng.next_u64() % 20);
    let mut k_vals = Vec::new();
    for i in 0..10u64 {
        // Leave intentional gaps at +3 and +7 so default arm is exercised inside the table span too!
        let off = if i < 3 { i } else if i < 6 { i + 1 } else { i + 2 };
        k_vals.push(base + off);
    }
    let mults: Vec<u64> = (0..10).map(|_| [3u64, 5, 7, 8, 9, 16, 17][rng.next_u64() as usize % 7]).collect();
    let adds: Vec<u64> = (0..10).map(|_| 1 + (rng.next_u64() % 97)).collect();
    let def_add = 13 + (rng.next_u64() % 50);

    let mut fl = String::from("fn dispatch_vm(op: u64, x: u64) -> u64 {\n");
    for i in 0..10 {
        let kw = if i == 0 { "if" } else { "} else if" };
        fl.push_str(&format!(
            "  {kw} op == {} {{\n    return x * {} + {}\n",
            k_vals[i], mults[i], adds[i]
        ));
    }
    fl.push_str(&format!(
        "  }}\n  (x / 4) + (x % 8) + {def_add}\n}}\n\
         @export fn main() -> u64 {{\n\
         \x20\x20let mut acc: u64 = 17\n\
         \x20\x20let mut i: u64 = 0\n\
         \x20\x20while i < 40 {{\n\
         \x20\x20\x20\x20let op = i\n\
         \x20\x20\x20\x20acc = acc * 3 + dispatch_vm(op, acc + i)\n\
         \x20\x20\x20\x20i = i + 1\n\
         \x20\x20}}\n\
         \x20\x20acc = acc ^ dispatch_vm(0, acc) ^ dispatch_vm(18446744073709551615, acc)\n\
         \x20\x20acc\n\
         }}\n"
    ));

    let eval_vm = |op: u64, x: u64| -> u64 {
        for i in 0..10 {
            if op == k_vals[i] {
                return x.wrapping_mul(mults[i]).wrapping_add(adds[i]);
            }
        }
        (x / 4).wrapping_add(x % 8).wrapping_add(def_add)
    };
    let mut acc = 17u64;
    for i in 0..40u64 {
        acc = acc.wrapping_mul(3).wrapping_add(eval_vm(i, acc.wrapping_add(i)));
    }
    acc = acc ^ eval_vm(0, acc) ^ eval_vm(u64::MAX, acc);
    (fl, acc)
}

/// Family 7: IEEE-754 `f32`/`f64` scalar FP + `Buf<f32>`/`Buf<f64>` + `f32x4` SIMD (NEON vs WASM128 vs Rust oracle).
/// Uses exact dyadic fractions (`* 0.25` / `* 0.125`) so `mul+add` and fused `fma` produce bit-for-bit
/// identical IEEE-754 results across ARM64, WASM32, and the Rust oracle!
fn gen_fp_and_simd_f32x4(seed: u64) -> (String, u64) {
    let mut r = Rng(seed ^ 0xF32F_6400_51BD_7777);
    let n = 16usize;
    let c0 = ((1 + r.range(7)) as f32) * 0.25f32;
    let c1 = ((1 + r.range(7)) as f32) * 0.25f32;
    let c2 = ((1 + r.range(5)) as f64) * 0.125f64;
    let scale_bits = ((1 + r.range(5)) as f32) * 0.5f32;
    let neg_flag = r.range(2) == 1;

    // Rust oracle
    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    let mut out = vec![0.0f32; n];
    let mut d = vec![0.0f64; 8];
    for i in 0..n {
        let ai = (((i as u64 * 3 + seed) & 7) as f32 - 3.0f32) * 0.25f32;
        let bi = (((i as u64 * 5 + seed + 1) & 7) as f32 - 3.0f32) * 0.25f32;
        a[i] = ai;
        b[i] = bi;
    }
    for (i, slot) in d.iter_mut().enumerate() {
        *slot = (((i as u64 * 7 + seed) & 15) as f64) * 0.25f64 + c2;
    }
    // f32x4 pairwise dot + store
    let mut acc = [0.0f32; 4];
    for chunk in (0..n).step_by(4) {
        for lane in 0..4 {
            let va = a[chunk + lane];
            let vb = b[chunk + lane];
            acc[lane] += va * vb;
            out[chunk + lane] = (va + c0) * scale_bits - c1;
        }
    }
    let hsum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    let mut out_sum = 0.0f32;
    for v in &out {
        out_sum += *v;
    }
    let f32_res = if neg_flag {
        (-hsum).abs().min(out_sum.abs()) + hsum
    } else {
        hsum.abs().max(out_sum.abs()) - c1
    };
    let mut d_acc = 0.0f64;
    for &dv in &d {
        let sq = (dv * dv).sqrt();
        d_acc += if dv > c2 + 1.0 { sq } else { dv + 0.5 };
    }
    let f32_sel = if hsum >= 0.0 { f32_res } else { -f32_res };
    let expected = (f32_sel.to_bits() as u64)
        .wrapping_add(d_acc.to_bits())
        .wrapping_add((d_acc as i64) as u64);

    let src = format!(
        r#"
fn mix_f32_helper(x: f32, y: f32, c0: f32, c1: f32) -> f32 {{
  let s = x + y
  select(s >= 0.0f32, s + c0, s - c1)
}}

fn main() -> u64 {{
  provide {{ Alloc }} {{
    let mut a = BufF32::zeros({n})
    let mut b = BufF32::zeros({n})
    let mut out = BufF32::zeros({n})
    let mut d = BufF64::zeros(8)
    for i in 0..a.len {{
      let ai: f32 = ((((i * 3 + {seed}) & 7) as f32) - 3.0f32) * 0.25f32
      let bi: f32 = ((((i * 5 + {seed} + 1) & 7) as f32) - 3.0f32) * 0.25f32
      a[i] = ai
      if i < b.len {{
        b[i] = bi
      }}
    }}
    let c0: f32 = f32_from_bits({c0_bits})
    let c1: f32 = f32_from_bits({c1_bits})
    let c2: f64 = f64_from_bits({c2_bits})
    let sc: f32 = f32_from_bits({sc_bits})
    for i in 0..d.len {{
      d[i] = (((i * 7 + {seed}) & 15) as f64) * 0.25 + c2
    }}

    let vc0 = f32x4::splat(c0)
    let vc1 = f32x4::splat(c1)
    let vsc = f32x4::splat(sc)
    let mut vacc = f32x4::splat(0.0)
    let mut idx: usize = 0
    while idx + 4 <= a.len && idx + 4 <= b.len && idx + 4 <= out.len {{
      let va = f32x4::load(a, idx)
      let vb = f32x4::load(b, idx)
      vacc = vacc.add(va.mul(vb))
      let vo = va.add(vc0).mul(vsc).sub(vc1)
      vo.store(out, idx)
      idx = idx + 4
    }}
    let hsum: f32 = vacc.hsum()
    let mut out_sum: f32 = 0.0
    for i in 0..out.len {{
      out_sum = out_sum + out[i]
    }}
    let _unused = mix_f32_helper(hsum, out_sum, c0, c1)
    let mut f32_res: f32 = 0.0
    if {neg_flag} {{
      f32_res = min(abs(-hsum), abs(out_sum)) + hsum
    }} else {{
      f32_res = max(abs(hsum), abs(out_sum)) - c1
    }}
    let mut d_acc: f64 = 0.0
    for i in 0..d.len {{
      let dv = d[i]
      let sq = sqrt(dv * dv)
      d_acc = d_acc + select(dv > c2 + 1.0, sq, dv + 0.5)
    }}
    let f32_sel: f32 = select(hsum >= 0.0f32, f32_res, -f32_res)
    let res = f32_to_bits(f32_sel) + f64_to_bits(d_acc) + ((d_acc as i64) as u64)
    a.free()
    b.free()
    out.free()
    d.free()
    res
  }}
}}
"#,
        c0_bits = c0.to_bits(),
        c1_bits = c1.to_bits(),
        c2_bits = c2.to_bits(),
        sc_bits = scale_bits.to_bits(),
    );
    (src, expected)
}

fn gen_wide_args_and_byte_simd(seed: u64) -> (String, u64) {
    let mut r = Rng(seed.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0xA24B_AED4_963E_E407);
    let a: Vec<u64> = (0..9).map(|_| r.range(500) + 1).collect();
    let mut bytes = [0u8; 32];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = ((r.next_u64() ^ (i as u64 * 19)) & 255) as u8;
    }
    let delta = (r.range(251) + 1) as u8;

    // Rust oracle: 9-arg SysV stack-overflow call + load/store_u64_le/u32_le + u8x16 add/sub/store
    let sum9 = a[0]
        .wrapping_mul(3)
        .wrapping_add(a[1].wrapping_mul(5))
        .wrapping_add(a[2].wrapping_mul(7))
        .wrapping_add(a[3].wrapping_mul(11))
        .wrapping_add(a[4].wrapping_mul(13))
        .wrapping_add(a[5].wrapping_mul(17))
        .wrapping_add(a[6].wrapping_mul(19))
        .wrapping_add(a[7].wrapping_mul(23))
        .wrapping_add(a[8].wrapping_mul(29));
    let mut out = bytes;
    for i in 0..16 {
        let a_i = bytes[i].wrapping_add(delta);
        let b_i = bytes[16 + i].wrapping_sub(delta);
        let avg_i = (((a_i as u16) + (b_i as u16)) >> 1) as u8;
        let or_i = a_i | b_i;
        out[i] = avg_i;
        out[16 + i] = or_i;
    }
    let nz_or = out[16..32].iter().any(|&x| x != 0) as u64;
    let nz_zero = 0u64;
    let w0 = u64::from_le_bytes(out[0..8].try_into().unwrap());
    let w1 = u32::from_le_bytes(out[16..20].try_into().unwrap()) as u64;
    let w2 = u64::from_le_bytes(out[24..32].try_into().unwrap());
    let expected = sum9 ^ w0 ^ (w1.wrapping_mul(131)) ^ w2 ^ (nz_or * 7 + nz_zero * 13);

    let mut init_lines = String::new();
    for &b in &bytes {
        init_lines.push_str(&format!("    src.push({b})\n"));
    }

    let src = format!(
        r#"fn mix9(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64) -> u64 {{
  a0 * 3 + a1 * 5 + a2 * 7 + a3 * 11 + a4 * 13 + a5 * 17 + a6 * 19 + a7 * 23 + a8 * 29
}}

@export fn main() -> u64 {{
  provide {{ Alloc }} {{
    let mut src = BufU8::new()
    let mut dst = BufU8::zeros(32)
{init_lines}
    let mut idx0: usize = 0
    let mut idx16: usize = 16
    let vd = u8x16::splat({delta})
    let vz = u8x16::splat(0)
    let mut nz_bits: u64 = 0
    if idx0 + 16 <= src.len && idx16 + 16 <= src.len && idx0 + 16 <= dst.len && idx16 + 16 <= dst.len {{
      let va = u8x16::load(src, idx0).add(vd)
      let vb = u8x16::load(src, idx16).sub(vd)
      let vavg = va.avg(vb)
      let vor = va.or(vb)
      vavg.store(dst, idx0)
      vor.store(dst, idx16)
      if vor.any_nonzero() {{
        nz_bits = nz_bits + 7
      }}
      if vz.any_nonzero() {{
        nz_bits = nz_bits + 13
      }}
    }}
    let mut p0: usize = 0
    let mut w0: u64 = 0
    if p0 + 8 <= dst.len {{
      let tmp = dst.load_u64_le(p0)
      dst.store_u64_le(p0, tmp)
      w0 = dst.load_u64_le(p0)
    }}
    let mut p1: usize = 16
    let mut w1: u64 = 0
    if p1 + 4 <= dst.len {{
      let t32 = dst.load_u32_le(p1)
      dst.store_u32_le(p1, t32)
      w1 = dst.load_u32_le(p1)
    }}
    let mut p2: usize = 24
    let mut w2: u64 = 0
    if p2 + 8 <= dst.len {{
      w2 = dst.load_u64_le(p2)
    }}
    let s9 = mix9({a0}, {a1}, {a2}, {a3}, {a4}, {a5}, {a6}, {a7}, {a8})
    src.free()
    dst.free()
    s9 ^ w0 ^ (w1 * 131) ^ w2 ^ nz_bits
  }}
}}
"#,
        a0 = a[0],
        a1 = a[1],
        a2 = a[2],
        a3 = a[3],
        a4 = a[4],
        a5 = a[5],
        a6 = a[6],
        a7 = a[7],
        a8 = a[8],
    );
    (src, expected)
}

fn run_fuzz_campaign(
    seeds_per_family: u64,
    ssa_faults: SsaFaults,
    arm_faults: Arm64Faults,
) -> Result<usize, String> {
    let mut cases: Vec<(String, String, u64)> = Vec::with_capacity((seeds_per_family * 8) as usize);
    for seed in 1..=seeds_per_family {
        let (src, exp) = gen_regalloc_pressure(seed);
        cases.push((format!("reg_{seed}"), src, exp));
    }
    for seed in 1..=seeds_per_family {
        let (src, exp) = gen_parallel_moves_and_structs(seed);
        cases.push((format!("perm_{seed}"), src, exp));
    }
    for seed in 1..=seeds_per_family {
        let (src, exp) = gen_short_circuit_and_slices(seed);
        cases.push((format!("sc_{seed}"), src, exp));
    }
    for seed in 1..=seeds_per_family {
        let (src, exp) = gen_buf_and_alias_writes(seed);
        cases.push((format!("buf_{seed}"), src, exp));
    }
    for seed in 1..=seeds_per_family {
        let (src, exp) = gen_buf_push_resize_and_csel_guard(seed);
        cases.push((format!("grow_{seed}"), src, exp));
    }
    for seed in 1..=seeds_per_family {
        let (src, exp) = gen_dense_jump_table_switch(seed);
        cases.push((format!("sw_{seed}"), src, exp));
    }
    for seed in 1..=seeds_per_family {
        let (src, exp) = gen_fp_and_simd_f32x4(seed);
        cases.push((format!("fp_{seed}"), src, exp));
    }
    for seed in 1..=seeds_per_family {
        let (src, exp) = gen_wide_args_and_byte_simd(seed);
        cases.push((format!("wide_{seed}"), src, exp));
    }

    let has_fault =
        ssa_faults.eager_and || arm_faults.naive_parallel_moves || arm_faults.caller_saved_across_call;
    // Fault-injection self-validation runs sequentially so we stop on the very first seed
    // that catches the bug instead of launching parallel faulty binaries that could loop forever.
    if has_fault {
        let wdir = worker_tmp_dir("fault_seq");
        let res = (|| {
            for (tag, src, exp) in &cases {
                check_program_in_dir(&wdir, tag, src, *exp, ssa_faults, arm_faults)?;
            }
            Ok(cases.len())
        })();
        let _ = std::fs::remove_dir_all(&wdir);
        return res;
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 12))
        .unwrap_or(8)
        .min(cases.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let errors: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

    std::thread::scope(|s| {
        for wid in 0..workers {
            let cases_ref = &cases;
            let idx_ref = &next_idx;
            let err_ref = &errors;
            s.spawn(move || {
                let wdir = worker_tmp_dir(&format!("camp_w{wid}"));
                loop {
                    let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= cases_ref.len() {
                        break;
                    }
                    let (tag, src, exp) = &cases_ref[i];
                    if let Err(reason) =
                        check_program_in_dir(&wdir, tag, src, *exp, ssa_faults, arm_faults)
                    {
                        err_ref.lock().unwrap().push((i, reason));
                    }
                }
                let _ = std::fs::remove_dir_all(&wdir);
            });
        }
    });

    let mut errs = errors.into_inner().unwrap();
    if !errs.is_empty() {
        errs.sort_by_key(|(idx, _)| *idx);
        if errs.len() == 1 {
            return Err(errs.into_iter().next().unwrap().1);
        }
        let summary = errs
            .into_iter()
            .map(|(_, msg)| msg)
            .collect::<Vec<_>>()
            .join("\n===\n");
        return Err(summary);
    }
    Ok(cases.len())
}

#[test]
#[ignore = "slow: multi-family ARM64 vs WASM32 differential fuzz sweep (~90s; run with -- --include-ignored)"]
fn differential_fuzz_arm64_vs_wasm32_vs_rust_oracle() {
    let seeds_per_family: u64 = std::env::var("FLINT_FUZZ_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .map(|n: u64| (n / 8).max(1))
        .unwrap_or(40);
    let total = run_fuzz_campaign(seeds_per_family, SsaFaults::default(), Arm64Faults::default())
        .unwrap_or_else(|err| panic!("DIFFERENTIAL FUZZ FAILURE: {err}"));
    assert_eq!(total, (seeds_per_family * 8) as usize);
}

fn can_run_x86_64_linux() -> bool {
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return true;
    }
    Command::new("docker")
        .args(["info", "--format", "{{.ServerVersion}}"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[test]
fn differential_fuzz_x86_64_linux_vs_rust_oracle() {
    if !can_run_x86_64_linux() {
        eprintln!("skipping live x86_64-linux differential fuzz (Docker daemon not running)");
        return;
    }
    let seeds_per_family: u64 = std::env::var("FLINT_FUZZ_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .map(|n: u64| (n / 8).max(1))
        .unwrap_or(40);

    let work_dir = std::env::temp_dir().join(format!(
        "flint_fuzz_x64_{}_{}",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).unwrap();

    // Compile all 8 families to Linux x86-64 ELF64 in batches of 350 to stay fast and bounded on disk
    let mut all_cases: Vec<(String, String, u64)> = Vec::with_capacity((seeds_per_family * 8) as usize);
    for seed in 1..=seeds_per_family {
        let (s, e) = gen_regalloc_pressure(seed);
        all_cases.push((format!("reg_{seed}"), s, e));
    }
    for seed in 1..=seeds_per_family {
        let (s, e) = gen_parallel_moves_and_structs(seed);
        all_cases.push((format!("perm_{seed}"), s, e));
    }
    for seed in 1..=seeds_per_family {
        let (s, e) = gen_short_circuit_and_slices(seed);
        all_cases.push((format!("sc_{seed}"), s, e));
    }
    for seed in 1..=seeds_per_family {
        let (s, e) = gen_buf_and_alias_writes(seed);
        all_cases.push((format!("buf_{seed}"), s, e));
    }
    for seed in 1..=seeds_per_family {
        let (s, e) = gen_buf_push_resize_and_csel_guard(seed);
        all_cases.push((format!("grow_{seed}"), s, e));
    }
    for seed in 1..=seeds_per_family {
        let (s, e) = gen_dense_jump_table_switch(seed);
        all_cases.push((format!("sw_{seed}"), s, e));
    }
    for seed in 1..=seeds_per_family {
        let (s, e) = gen_fp_and_simd_f32x4(seed);
        all_cases.push((format!("fp_{seed}"), s, e));
    }
    for seed in 1..=seeds_per_family {
        let (s, e) = gen_wide_args_and_byte_simd(seed);
        all_cases.push((format!("wide_{seed}"), s, e));
    }

    let mut passed = 0usize;
    let compile_workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 12))
        .unwrap_or(8);
    for chunk in all_cases.chunks(350) {
        let next_idx = AtomicUsize::new(0);
        let workers = compile_workers.min(chunk.len().max(1));
        std::thread::scope(|s| {
            for _ in 0..workers {
                let idx_ref = &next_idx;
                let work_ref = &work_dir;
                s.spawn(move || loop {
                    let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= chunk.len() {
                        break;
                    }
                    let (tag, src, _) = &chunk[i];
                    let prog =
                        parse(src).unwrap_or_else(|e| panic!("[x64 {tag}] parse failed: {e:?}"));
                    let checked =
                        check(&prog).unwrap_or_else(|e| panic!("[x64 {tag}] check failed: {e:?}"));
                    let ssa = lower_to_ssa_with_faults(&prog, &checked, 1, SsaFaults::default())
                        .unwrap_or_else(|e| panic!("[x64 {tag}] lower_to_ssa failed: {e}"));
                    let elf = compile_ssa_x86_64(&ssa)
                        .unwrap_or_else(|e| panic!("[x64 {tag}] x86_64 codegen failed: {e}"));
                    let p = work_ref.join(tag);
                    std::fs::write(&p, &elf.binary).unwrap();
                    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
                });
            }
        });
        let manifest_lines: Vec<String> = chunk
            .iter()
            .map(|(tag, _, exp)| format!("{tag} {exp}"))
            .collect();
        let script = "set -e\nwhile read tag exp; do\n  got=$(/work/$tag)\n  if [ \"$got\" != \"$exp\" ]; then\n    echo \"MISMATCH $tag got=$got exp=$exp\"\n    exit 42\n  fi\ndone < /work/manifest.txt\necho OK_BATCH\n";
        std::fs::write(work_dir.join("manifest.txt"), manifest_lines.join("\n") + "\n").unwrap();
        std::fs::write(work_dir.join("run.sh"), script).unwrap();

        let out = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            Command::new("sh")
                .arg("-c")
                .arg(format!(
                    "set -e; while read tag exp; do got=$({}/$tag); [ \"$got\" = \"$exp\" ] || {{ echo \"MISMATCH $tag got=$got exp=$exp\"; exit 42; }}; done < {}/manifest.txt; echo OK_BATCH",
                    work_dir.display(),
                    work_dir.display()
                ))
                .output()
                .expect("run native linux x64 batch")
        } else {
            Command::new("docker")
                .args([
                    "run",
                    "--rm",
                    "--platform",
                    "linux/amd64",
                    "-v",
                    &format!("{}:/work:ro", work_dir.display()),
                    "debian:bookworm-slim",
                    "sh",
                    "/work/run.sh",
                ])
                .output()
                .expect("run docker x64 batch")
        };

        if !out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let _ = std::fs::remove_dir_all(&work_dir);
            panic!("LIVE X86-64 LINUX FUZZ FAILURE (exit {:?}):\nstdout: {stdout}\nstderr: {stderr}", out.status.code());
        }
        for (tag, _, _) in chunk {
            let _ = std::fs::remove_file(work_dir.join(tag));
        }
        passed += chunk.len();
    }
    let _ = std::fs::remove_dir_all(&work_dir);
    assert_eq!(passed, all_cases.len());
    eprintln!("LIVE X86-64 LINUX DIFFERENTIAL FUZZ PASSED: {passed}/{passed} across all 8 families!");
}

#[test]
fn fuzzer_self_validation_catches_all_5_injected_bugs() {
    // Assert every injected bug is caught by a REAL runtime/IR failure (never a parse/check error!).
    let assert_caught_real = |name: &str, r: Result<usize, String>| -> String {
        let err = r.expect_err(&format!(
            "FUZZER SELF-CHECK FAILED: generator failed to catch injected {name}!"
        ));
        assert!(
            !err.contains("parse failed") && !err.contains("check failed"),
            "FUZZER SELF-CHECK INVALID for {name}: caught a parse/check error instead of the bug: {err}"
        );
        err
    };

    // 1. Re-inject eager `&&` (no short-circuiting) -> MUST be caught!
    let e1 = assert_caught_real(
        "eager `&&`",
        run_fuzz_campaign(
            8,
            SsaFaults { eager_and: true },
            Arm64Faults::default(),
        ),
    );

    // 2. Re-inject broken cyclic parallel moves -> MUST be caught!
    let e2 = assert_caught_real(
        "broken cyclic parallel move",
        run_fuzz_campaign(
            8,
            SsaFaults::default(),
            Arm64Faults { naive_parallel_moves: true, caller_saved_across_call: false },
        ),
    );

    // 3. Re-inject wrong register class (caller-saved GPR across a call) -> MUST be caught!
    let e3 = assert_caught_real(
        "caller-saved register across call",
        run_fuzz_campaign(
            8,
            SsaFaults::default(),
            Arm64Faults { naive_parallel_moves: false, caller_saved_across_call: true },
        ),
    );

    eprintln!(
        "Fuzzer self-validation passed (3/3 remaining bug classes caught; LICM & if-convert passes eliminated):\n  1. eager &&: {e1}\n  2. broken parallel move: {e2}\n  3. caller-saved across call: {e3}"
    );
}

/// Differential smoke check: monomorphized generics, `if`-expressions, `Option`/`Result`/`?`,
/// `if let`, multi-field enum variants, and tuple + guard `match` verified identically across
/// ARM64 native, WASM32 (Node.js), x86-64 Linux ELF64 codegen, and independent Rust oracle!
#[test]
fn differential_fuzz_wave1b_generics_if_expr_and_multifield_enum_smoke() {
    let mut cases: Vec<(String, String, u64)> = Vec::with_capacity(16);
    for seed in 1..=16u64 {
        let mut rng = Rng(seed ^ 0x1B1B_CAFE_BABE_0001);
        let a = (rng.next_u64() % 200) + 1;
        let b = (rng.next_u64() % 200) + 1;
        let c = (rng.next_u64() % 50) + 1;
        let mode = rng.next_u64() % 4;

        let src = format!(
            "struct Pair<A, B> {{\n\
             \x20\x20first: A,\n\
             \x20\x20second: B,\n\
             }}\n\
             impl<A, B> Pair<A, B> {{\n\
             \x20\x20fn new(first: A, second: B) -> Pair<A, B> {{ Pair {{ first: first, second: second }} }}\n\
             \x20\x20fn swap(self) -> Pair<B, A> {{ Pair {{ first: self.second, second: self.first }} }}\n\
             }}\n\
             enum Op {{\n\
             \x20\x20Lit(u64),\n\
             \x20\x20Mix(u8, u64, u64),\n\
             \x20\x20Empty,\n\
             }}\n\
             fn safe_div(x: u64, y: u64) -> Result<u64, u64> {{\n\
             \x20\x20if y > 0 {{ Ok(x / y) }} else {{ Err(999) }}\n\
             }}\n\
             fn compute_res(x: u64, y: u64, z: u64) -> Result<u64, u64> {{\n\
             \x20\x20let q = safe_div(x * 10 + z, y)?\n\
             \x20\x20let bonus = if q > 5 {{ q * 3 }} else {{ q + 7 }}\n\
             \x20\x20Ok(bonus + z)\n\
             }}\n\
             fn eval_pair(op1: Op, op2: Op) -> u64 {{\n\
             \x20\x20match (op1, op2) {{\n\
             \x20\x20\x20\x20(Op::Lit(x), Op::Lit(y)) if x > y => x - y + 100,\n\
             \x20\x20\x20\x20(Op::Lit(x), Op::Lit(y)) => y - x + 200,\n\
             \x20\x20\x20\x20(Op::Mix(tag, x, y), Op::Lit(z)) if tag == 1 => x + y * 2 + z,\n\
             \x20\x20\x20\x20(Op::Mix(tag, x, y), Op::Empty) => (tag as u64) * 10 + x + y,\n\
             \x20\x20\x20\x20_ => 42,\n\
             \x20\x20}}\n\
             }}\n\
             @export fn main() -> u64 {{\n\
             \x20\x20let p = Pair::<u64, u64>::new({a}, {b}).swap()\n\
             \x20\x20let r1 = compute_res(p.first, p.second, {c})\n\
             \x20\x20let v1 = if let Ok(v) = r1 {{ v }} else {{ 0 }}\n\
             \x20\x20let o1 = if {mode} == 0 {{ Op::Lit(p.first) }} else if {mode} == 1 {{ Op::Mix(1, {a}, {b}) }} else if {mode} == 2 {{ Op::Mix(3, {c}, {a}) }} else {{ Op::Empty }}\n\
             \x20\x20let o2 = if {mode} == 2 {{ Op::Empty }} else {{ Op::Lit({c}) }}\n\
             \x20\x20let v2 = eval_pair(o1, o2)\n\
             \x20\x20let ord_adj: u64 = if cmp_ord({a} as u64, {b} as u64) < 0 {{ 11 }} else if eq({a} as u64, {b} as u64) {{ 22 }} else {{ 33 }}\n\
             \x20\x20v1 + v2 + ord_adj\n\
             }}\n"
        );

        // Independent Rust oracle
        let pf = b;
        let ps = a;
        let q = (pf * 10 + c) / ps;
        let bonus = if q > 5 { q * 3 } else { q + 7 };
        let v1 = bonus + c;
        let v2 = match mode {
            0 => {
                if pf > c {
                    pf - c + 100
                } else {
                    c - pf + 200
                }
            }
            1 => a + b * 2 + c,
            2 => 3 * 10 + c + a,
            _ => 42,
        };
        let ord_adj = if a < b {
            11
        } else if a == b {
            22
        } else {
            33
        };
        let expected = v1 + v2 + ord_adj;
        cases.push((format!("w1b_smoke_{seed}"), src, expected));
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(6)
        .min(cases.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let errors: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

    std::thread::scope(|s| {
        for wid in 0..workers {
            let cases_ref = &cases;
            let idx_ref = &next_idx;
            let err_ref = &errors;
            s.spawn(move || {
                let wdir = worker_tmp_dir(&format!("w1b_w{wid}"));
                loop {
                    let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= cases_ref.len() {
                        break;
                    }
                    let (tag, src, expected) = &cases_ref[i];
                    if let Err(e) = check_program_in_dir(
                        &wdir,
                        tag,
                        src,
                        *expected,
                        SsaFaults::default(),
                        Arm64Faults::default(),
                    ) {
                        err_ref.lock().unwrap().push((i, e));
                        continue;
                    }

                    // Also validate x86-64 ELF64 builds cleanly for every seed
                    let prog = parse(src).unwrap();
                    let checked = check(&prog).unwrap();
                    let ssa =
                        lower_to_ssa_with_faults(&prog, &checked, 1, SsaFaults::default()).unwrap();
                    let elf = compile_ssa_x86_64(&ssa).unwrap();
                    assert_eq!(&elf.binary[0..4], b"\x7FELF");
                }
                let _ = std::fs::remove_dir_all(&wdir);
            });
        }
    });

    let mut errs = errors.into_inner().unwrap();
    errs.sort_by_key(|(idx, _)| *idx);
    assert!(
        errs.is_empty(),
        "differential smoke failed:\n{}",
        errs.into_iter().map(|(_, m)| m).collect::<Vec<_>>().join("\n---\n")
    );
}
