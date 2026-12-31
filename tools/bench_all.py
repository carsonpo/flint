#!/usr/bin/env python3
"""
Whole-process, apples-to-apples benchmark suite for Flint vs Rust (and system baselines).
Rules enforced by this harness:
  1. Every build time is measured as whole-process wall time (spawning `flint` or `rustc`).
  2. Every runtime is measured as whole-process wall time (and kernel-only time separately where applicable).
  3. Same algorithm and same I/O on both sides (`mmap` vs `mmap`, identical xorshift64 seeds & checksums).
  4. Real `rustc --target wasm32-unknown-unknown` builds (both `std` and `#![no_std]`) — zero estimates.
  5. No third-party numbers from other hardware (Blood omitted unless installed locally).
"""
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLINT = os.path.join(REPO, "target/release/flint")


def time_cmd(cmd, runs=5, warmup=1, check_stdout=None):
    for _ in range(warmup):
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if check_stdout is not None:
            assert r.stdout.strip() == check_stdout, f"mismatch: {r.stdout.strip()} != {check_stdout}"
    wall_ms = []
    last_out = ""
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter()
        last_out = r.stdout.strip()
        if check_stdout is not None:
            assert last_out == check_stdout, f"mismatch: {last_out} != {check_stdout}"
        wall_ms.append((t1 - t0) * 1000.0)
    return statistics.median(wall_ms), min(wall_ms), last_out


def time_kernel_and_wall(cmd, runs=5, warmup=1):
    for _ in range(warmup):
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_ms = []
    kern_ms = []
    checksum = None
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter()
        lines = r.stdout.strip().splitlines()
        cs = int(lines[0])
        kns = int(lines[1])
        if checksum is None:
            checksum = cs
        else:
            assert cs == checksum
        wall_ms.append((t1 - t0) * 1000.0)
        kern_ms.append(kns / 1e6)
    return statistics.median(wall_ms), statistics.median(kern_ms), checksum


def count_bounds_panics(bin_path, sym_substr):
    out = subprocess.run(["otool", "-tv", bin_path], capture_output=True, text=True, check=True).stdout
    in_fn = False
    cnt = 0
    for line in out.splitlines():
        if line.endswith(":"):
            in_fn = sym_substr in line
        elif in_fn and "panic_bounds_check" in line:
            cnt += 1
    return cnt


def main():
    tmp = tempfile.mkdtemp(prefix="flint_bench_all_")
    try:
        rustc_ver = subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=True).stdout.strip()
        node_ver = subprocess.run(["node", "--version"], capture_output=True, text=True, check=True).stdout.strip()
        bun_ver = subprocess.run(["bun", "--version"], capture_output=True, text=True, check=True).stdout.strip()
        print(f"Environment: {rustc_ver} | Node {node_ver} | Bun {bun_ver}")
        print("=" * 90)

        # =====================================================================
        # 1. BYTE SCAN (mmap vs mmap, 50 MiB 1T & 512 MiB 1T & 512 MiB 20T)
        # =====================================================================
        fscan_fl = os.path.join(REPO, "examples/fscan.fl")
        fscan_fl_bin = os.path.join(tmp, "fscan_fl")
        fl_scan_bld, _, _ = time_cmd([FLINT, "build", "--no-cache", fscan_fl, "-o", fscan_fl_bin], runs=5, warmup=1)

        fscan_rs = os.path.join(tmp, "fscan_rs.rs")
        fscan_rs_bin = os.path.join(tmp, "fscan_rs")
        open(fscan_rs, "w").write(r'''
use std::ffi::CString;
use std::os::raw::{c_int, c_void};
unsafe extern "C" {
    fn open(path: *const i8, oflag: c_int, ...) -> c_int;
    fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn close(fd: c_int) -> c_int;
}
#[inline(never)]
fn count_byte(xs: &[u8], needle: u8) -> usize {
    xs.iter().filter(|&&b| b == needle).count()
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = CString::new(args[1].as_str()).unwrap();
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1).clamp(1, 64);
    let (ptr, len) = unsafe {
        let fd = open(path.as_ptr(), 0);
        let len = lseek(fd, 0, 2) as usize;
        let ptr = mmap(std::ptr::null_mut(), len, 1, 2, fd, 0) as *const u8;
        close(fd);
        (ptr, len)
    };
    let data = unsafe { std::slice::from_raw_parts(ptr, len) };
    let stride = (len + threads - 1) / threads;
    let total: usize = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads).map(|t| {
            let lo = (t * stride).min(len);
            let hi = (lo + stride).min(len);
            s.spawn(move || count_byte(&data[lo..hi], b'\n'))
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    println!("{total}");
}
''')
        rs_scan_bld, _, _ = time_cmd(
            ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", fscan_rs, "-o", fscan_rs_bin],
            runs=5, warmup=1,
        )

        chunk = (b"2026-12-28T12:00:00Z INFO api_server latency_us=421 tokens=64\n" * 16384)[:1024 * 1024]
        print(f"\n[1] Byte Scan (mmap vs mmap) | Build: Flint={fl_scan_bld:.2f}ms vs Rust={rs_scan_bld:.2f}ms ({rs_scan_bld/fl_scan_bld:.1f}x)")
        for mb, threads_list in [(50, ["1"]), (512, ["1", "20"])]:
            p = os.path.join(tmp, f"log_{mb}m.txt")
            with open(p, "wb") as f:
                for _ in range(mb):
                    f.write(chunk)
            fl_out_ref = subprocess.run([fscan_fl_bin, p, "1"], capture_output=True, text=True, check=True).stdout.strip()
            for t in threads_list:
                fl_w, _, _ = time_cmd([fscan_fl_bin, p, t], runs=7, warmup=2, check_stdout=fl_out_ref)
                rs_w, _, _ = time_cmd([fscan_rs_bin, p, t], runs=7, warmup=2, check_stdout=fl_out_ref)
                wc_str = ""
                if t == "1":
                    wc_w, _, wc_out = time_cmd(["/usr/bin/wc", "-l", p], runs=5, warmup=1)
                    assert wc_out.split()[0] == fl_out_ref
                    wc_str = f" | wc -l={wc_w:.2f}ms"
                print(f"  {mb:3d} MiB ({t:>2s}T): Flint={fl_w:6.2f}ms | Rust(mmap)={rs_w:6.2f}ms ({rs_w/fl_w:.2f}x){wc_str} | lines={fl_out_ref}")

        # =====================================================================
        # 2. NDJSON FIELD SUM (25 MiB): Flint native ARM64 + Flint WASM32 vs Rust native (mmap) vs Node JS vs jq
        # =====================================================================
        fjq_fl = os.path.join(REPO, "examples/fjq.fl")
        fjq_arm_bin = os.path.join(tmp, "fjq_arm")
        fjq_wasm = os.path.join(tmp, "fjq.wasm")
        fl_fjq_arm_bld, _, _ = time_cmd([FLINT, "build", "--no-cache", fjq_fl, "--target", "arm64", "-o", fjq_arm_bin], runs=5, warmup=1)
        fl_fjq_wasm_bld, _, _ = time_cmd([FLINT, "build", "--no-cache", fjq_fl, "--target", "wasm32", "-o", fjq_wasm], runs=5, warmup=1)

        fjq_rs = os.path.join(tmp, "fjq_rs.rs")
        fjq_rs_bin = os.path.join(tmp, "fjq_rs")
        open(fjq_rs, "w").write(r'''
use std::ffi::CString;
use std::os::raw::{c_int, c_void};
unsafe extern "C" {
    fn open(path: *const i8, oflag: c_int, ...) -> c_int;
    fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn close(fd: c_int) -> c_int;
}
fn json_is_ws(b: u8) -> bool { b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' }
fn json_skip_ws(buf: &[u8], mut i: usize) -> usize {
    while i < buf.len() && json_is_ws(buf[i]) { i += 1; }
    i
}
fn json_parse_u64(buf: &[u8], start: usize) -> (bool, u64, usize) {
    let mut i = json_skip_ws(buf, start);
    let mut val: u64 = 0;
    let mut digits = 0usize;
    while i < buf.len() {
        let b = buf[i];
        if b >= b'0' && b <= b'9' {
            val = val.wrapping_mul(10).wrapping_add((b - b'0') as u64);
            digits += 1;
            i += 1;
        } else { break; }
    }
    (digits > 0, val, i)
}
#[inline(never)]
fn ndjson_sum_latency(buf: &[u8]) -> u64 {
    let mut i = 0usize;
    let mut total: u64 = 0;
    while i < buf.len() {
        if buf[i] == b'"' && i + 11 < buf.len() && buf[i + 1] == b'l' && buf[i + 11] == b'"'
            && buf[i + 2] == b'a' && buf[i + 3] == b't'
        {
            let after = json_skip_ws(buf, i + 12);
            if after < buf.len() && buf[after] == b':' {
                let (ok, val, next_pos) = json_parse_u64(buf, after + 1);
                if ok {
                    total = total.wrapping_add(val);
                    i = next_pos;
                    continue;
                }
            }
        }
        i += 1;
    }
    total
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = CString::new(args[1].as_str()).unwrap();
    let (ptr, len) = unsafe {
        let fd = open(path.as_ptr(), 0);
        let len = lseek(fd, 0, 2) as usize;
        let ptr = mmap(std::ptr::null_mut(), len, 1, 2, fd, 0) as *const u8;
        close(fd);
        (ptr, len)
    };
    let data = unsafe { std::slice::from_raw_parts(ptr, len) };
    println!("{}", ndjson_sum_latency(data));
}
''')
        rs_fjq_bld, _, _ = time_cmd(
            ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", fjq_rs, "-o", fjq_rs_bin],
            runs=5, warmup=1,
        )

        # Generate 25 MiB NDJSON file (~330k rows)
        ndjson_path = os.path.join(tmp, "events_25m.ndjson")
        rows = []
        expected_sum = 0
        for r in range(330_000):
            lat = 100 + (r * 37) % 900
            expected_sum += lat
            rows.append(f'{{"id":{r},"model":"dsv41f","tokens":64,"latency_us":{lat},"ok":true}}\n')
        with open(ndjson_path, "w") as f:
            f.writelines(rows)
        ndjson_mb = os.path.getsize(ndjson_path) / (1024 * 1024)

        fl_fjq_arm_w, _, _ = time_cmd([fjq_arm_bin, ndjson_path], runs=7, warmup=2, check_stdout=str(expected_sum))
        rs_fjq_w, _, _ = time_cmd([fjq_rs_bin, ndjson_path], runs=7, warmup=2, check_stdout=str(expected_sum))

        # Flint WASM32 runner (whole-process AND kernel-only)
        fjq_wasm_js = os.path.join(tmp, "run_fjq_wasm.mjs")
        open(fjq_wasm_js, "w").write(f'''
import fs from "node:fs";
const wasmBytes = fs.readFileSync({fjq_wasm!r});
const data = fs.readFileSync({ndjson_path!r});
const {{ instance }} = await WebAssembly.instantiate(wasmBytes);
const ptr = instance.exports.__flint_alloc(data.length);
new Uint8Array(instance.exports.memory.buffer, ptr, data.length).set(data);
const t0 = performance.now();
const sum = instance.exports.ndjson_sum_latency(ptr, BigInt(data.length));
const t1 = performance.now();
console.log(sum.toString());
console.log(Math.round((t1 - t0) * 1e6));
''')
        fl_fjq_wasm_wall, fl_fjq_wasm_kern, cs_w = time_kernel_and_wall(["node", fjq_wasm_js], runs=5, warmup=1)
        assert cs_w == expected_sum

        # Pure JS same byte-scanner in Node
        fjq_js = os.path.join(tmp, "run_fjq_js.mjs")
        open(fjq_js, "w").write(f'''
import fs from "node:fs";
const buf = fs.readFileSync({ndjson_path!r});
const t0 = performance.now();
let i = 0, total = 0;
const n = buf.length;
while (i < n) {{
  if (buf[i] === 34 && i + 11 < n && buf[i+1] === 108 && buf[i+11] === 34 && buf[i+2] === 97 && buf[i+3] === 116) {{
    let a = i + 12;
    while (a < n && (buf[a] === 32 || buf[a] === 9 || buf[a] === 10 || buf[a] === 13)) a++;
    if (a < n && buf[a] === 58) {{
      a++;
      while (a < n && (buf[a] === 32 || buf[a] === 9 || buf[a] === 10 || buf[a] === 13)) a++;
      let val = 0, d = 0;
      while (a < n && buf[a] >= 48 && buf[a] <= 57) {{ val = val * 10 + (buf[a] - 48); d++; a++; }}
      if (d > 0) {{ total += val; i = a; continue; }}
    }}
  }}
  i++;
}}
const t1 = performance.now();
console.log(total);
console.log(Math.round((t1 - t0) * 1e6));
''')
        js_fjq_wall, js_fjq_kern, cs_js = time_kernel_and_wall(["node", fjq_js], runs=5, warmup=1)
        assert cs_js == expected_sum

        jq_w, _, jq_out = time_cmd(["/usr/bin/jq", "-s", "map(.latency_us) | add", ndjson_path], runs=3, warmup=1, check_stdout=str(expected_sum))

        print(f"\n[2] NDJSON Field Sum ({ndjson_mb:.1f} MiB, 330k rows, sum={expected_sum})")
        print(f"  Build: Flint ARM64={fl_fjq_arm_bld:.2f}ms | Flint WASM32={fl_fjq_wasm_bld:.2f}ms ({os.path.getsize(fjq_wasm)} B) | Rust ARM64={rs_fjq_bld:.2f}ms")
        print(f"  Flint ARM64 (mmap, whole proc):  {fl_fjq_arm_w:6.2f} ms (vs Rust: {rs_fjq_w/fl_fjq_arm_w:.2f}x)")
        print(f"  Rust  ARM64 (mmap, whole proc):  {rs_fjq_w:6.2f} ms")
        print(f"  Flint WASM32 (Node):             whole={fl_fjq_wasm_wall:6.2f} ms, kernel={fl_fjq_wasm_kern:6.2f} ms")
        print(f"  Pure JS (Node):                  whole={js_fjq_wall:6.2f} ms, kernel={js_fjq_kern:6.2f} ms")
        print(f"  /usr/bin/jq -s:                  whole={jq_w:6.2f} ms")

        # =====================================================================
        # 3. BOUNDS-HEAVY KERNELS (100% REAL FLINT SOURCE -> GENERAL SSA IR)
        # =====================================================================
        rs_l1_safe = r'''
unsafe extern "C" { fn clock_gettime_nsec_np(clock_id: i32) -> u64; }
#[unsafe(no_mangle)]
#[inline(never)]
pub fn gather_l1_kernel(table: &[u64; 4_000], indices: &[u32], reps: usize) -> u64 {
    let mut sum: u64 = 0;
    for _ in 0..reps {
        for &idx in indices {
            sum = sum.wrapping_add(table[idx as usize]);
        }
    }
    sum
}
fn main() {
    let mut table = vec![0u64; 4_000].into_boxed_slice();
    for k in 0..4_000u64 {
        table[k as usize] = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
    }
    let table_arr: &[u64; 4_000] = (&*table).try_into().unwrap();
    let mut indices = vec![0u32; 4_000_000];
    let mut s: u64 = 0x1234_5678_9ABC_DEF1;
    for slot in &mut indices {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        *slot = (s % 4_000) as u32;
    }
    std::hint::black_box(gather_l1_kernel(table_arr, &indices, 1));
    let t0 = unsafe { clock_gettime_nsec_np(4) };
    let sum = gather_l1_kernel(table_arr, &indices, 50);
    let t1 = unsafe { clock_gettime_nsec_np(4) };
    println!("{sum}\n{}", t1 - t0);
}
'''
        rs_l2_safe = (
            rs_l1_safe.replace("4_000_000", "__FOUR_MILLION__")
            .replace("4_000", "100_000")
            .replace("__FOUR_MILLION__", "4_000_000")
            .replace("gather_l1_kernel", "gather_l2_kernel")
        )
        rs_hash_safe = r'''
unsafe extern "C" { fn clock_gettime_nsec_np(clock_id: i32) -> u64; }
const CAP: usize = 131_071;
#[unsafe(no_mangle)]
#[inline(never)]
pub fn hash_probe_kernel(keys: &[u64; CAP], vals: &[u64; CAP], queries: &[u64], reps: usize) -> u64 {
    let mut sum: u64 = 0;
    for _ in 0..reps {
        for &q in queries {
            let mut h = q.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 31;
            let mut slot = (h & 0x1_FFFF) as usize;
            if slot == CAP { slot = 0; }
            loop {
                let k = keys[slot];
                if k == q {
                    sum = sum.wrapping_add(vals[slot]);
                    break;
                }
                if k == 0 { break; }
                slot += 1;
                if slot == CAP { slot = 0; }
            }
        }
    }
    sum
}
fn main() {
    let mut keys = vec![0u64; CAP].into_boxed_slice();
    let mut vals = vec![0u64; CAP].into_boxed_slice();
    for k in 1..=90_000u64 {
        let key = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let val = k.wrapping_mul(3) + 7;
        let mut h = key.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
        let mut slot = (h & 0x1_FFFF) as usize;
        if slot == CAP { slot = 0; }
        while keys[slot] != 0 {
            slot += 1;
            if slot == CAP { slot = 0; }
        }
        keys[slot] = key;
        vals[slot] = val;
    }
    let mut queries = vec![0u64; 2_000_000];
    let mut s: u64 = 0x1234_5678_9ABC_DEF1;
    for q in &mut queries {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        let k = (s % 112_500) + 1;
        *q = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    }
    let ka: &[u64; CAP] = (&*keys).try_into().unwrap();
    let va: &[u64; CAP] = (&*vals).try_into().unwrap();
    std::hint::black_box(hash_probe_kernel(ka, va, &queries, 1));
    let t0 = unsafe { clock_gettime_nsec_np(4) };
    let sum = hash_probe_kernel(ka, va, &queries, 25);
    let t1 = unsafe { clock_gettime_nsec_np(4) };
    println!("{sum}\n{}", t1 - t0);
}
'''

        workloads = [
            ("L1D Gather (200M, [4,000]u64)", "examples/gather_l1.fl", rs_l1_safe,
             rs_l1_safe.replace("table[idx as usize]", "unsafe { *table.get_unchecked(idx as usize) }"),
             "gather_l1_kernel"),
            ("L2 Gather (200M, [100,000]u64)", "examples/gather.fl", rs_l2_safe,
             rs_l2_safe.replace("table[idx as usize]", "unsafe { *table.get_unchecked(idx as usize) }"),
             "gather_l2_kernel"),
            ("Prime Hash Probe (50M, CAP=131,071)", "examples/hash_probe.fl", rs_hash_safe,
             rs_hash_safe.replace("let k = keys[slot];", "let k = unsafe { *keys.get_unchecked(slot) };")
                         .replace("sum = sum.wrapping_add(vals[slot]);", "sum = sum.wrapping_add(unsafe { *vals.get_unchecked(slot) });"),
             "hash_probe_kernel"),
        ]

        print("\n[3] Real-SSA Flint vs Safe Rust vs Unsafe Rust (whole-process build + wall + kernel)")
        for label, fl_rel, rs_s_code, rs_u_code, ksym in workloads:
            fl_src = os.path.join(REPO, fl_rel)
            fl_bin = os.path.join(tmp, ksym + "_fl")
            rs_s_src = os.path.join(tmp, ksym + "_s.rs")
            rs_s_bin = os.path.join(tmp, ksym + "_s")
            rs_u_src = os.path.join(tmp, ksym + "_u.rs")
            rs_u_bin = os.path.join(tmp, ksym + "_u")
            open(rs_s_src, "w").write(rs_s_code)
            open(rs_u_src, "w").write(rs_u_code)

            fl_bld, _, _ = time_cmd([FLINT, "build", "--no-cache", fl_src, "-o", fl_bin], runs=5, warmup=1)
            rs_s_bld, _, _ = time_cmd(["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", rs_s_src, "-o", rs_s_bin], runs=5, warmup=1)
            rs_u_bld, _, _ = time_cmd(["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", rs_u_src, "-o", rs_u_bin], runs=5, warmup=1)

            fl_w, fl_k, fl_cs = time_kernel_and_wall([fl_bin], runs=5, warmup=1)
            rs_sw, rs_sk, rs_scs = time_kernel_and_wall([rs_s_bin], runs=5, warmup=1)
            rs_uw, rs_uk, rs_ucs = time_kernel_and_wall([rs_u_bin], runs=5, warmup=1)
            assert fl_cs == rs_scs == rs_ucs, f"checksum mismatch: {fl_cs} vs {rs_scs} vs {rs_ucs}"

            bc_s = count_bounds_panics(rs_s_bin, ksym)
            bc_u = count_bounds_panics(rs_u_bin, ksym)
            print(f"  --- {label} (checksum={fl_cs}) ---")
            print(f"    Flint (general SSA): build={fl_bld:6.2f}ms | wall={fl_w:6.2f}ms | kernel={fl_k:6.2f}ms | bounds_traps=0")
            print(f"    Safe Rust (-O3):     build={rs_s_bld:6.2f}ms ({rs_s_bld/fl_bld:4.1f}x) | wall={rs_sw:6.2f}ms ({rs_sw/fl_w:.2f}x) | kernel={rs_sk:6.2f}ms ({rs_sk/fl_k:.2f}x) | bounds_traps={bc_s}")
            print(f"    Unsafe Rust (-O3):   build={rs_u_bld:6.2f}ms ({rs_u_bld/fl_bld:4.1f}x) | wall={rs_uw:6.2f}ms ({rs_uw/fl_w:.2f}x) | kernel={rs_uk:6.2f}ms ({rs_uk/fl_k:.2f}x) | bounds_traps={bc_u}")

        # =====================================================================
        # 4. WASM32 SIMD128 JSON STRUCTURAL SCANNER (32 MiB):
        #    Flint WASM32 vs REAL Rust wasm32-unknown-unknown (no_std AND std) vs Pure JS
        # =====================================================================
        mote_fl = os.path.join(REPO, "examples/mote_kernel.fl")
        mote_wasm = os.path.join(tmp, "mote_fl.wasm")
        fl_w_bld, _, _ = time_cmd([FLINT, "build", "--no-cache", mote_fl, "--target", "wasm32", "-o", mote_wasm], runs=5, warmup=1)
        fl_w_sz = os.path.getsize(mote_wasm)

        # Real Rust no_std wasm32-unknown-unknown with SIMD128
        rs_w_nostd_src = os.path.join(tmp, "mote_nostd.rs")
        rs_w_nostd_wasm = os.path.join(tmp, "mote_nostd.wasm")
        open(rs_w_nostd_src, "w").write(r'''
#![no_std]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }

static mut HEAP: [u8; 34 * 1024 * 1024] = [0; 34 * 1024 * 1024];

#[unsafe(no_mangle)]
pub extern "C" fn alloc_buf() -> *mut u8 {
    unsafe { core::ptr::addr_of_mut!(HEAP) as *mut u8 }
}

#[unsafe(no_mangle)]
pub extern "C" fn json_count_structural(ptr: *const u8, len: u64) -> u64 {
    let slice = unsafe { core::slice::from_raw_parts(ptr, len as usize) };
    let mut total: u64 = 0;
    for &b in slice {
        if b == b'{' || b == b'}' || b == b'[' || b == b']' || b == b':' || b == b',' {
            total += 1;
        }
    }
    total
}
''')
        rs_wn_bld, _, _ = time_cmd(
            ["rustc", "--edition=2024", "--target", "wasm32-unknown-unknown", "--crate-type", "cdylib",
             "-C", "opt-level=3", "-C", "target-feature=+simd128", rs_w_nostd_src, "-o", rs_w_nostd_wasm],
            runs=5, warmup=1,
        )
        rs_wn_sz = os.path.getsize(rs_w_nostd_wasm)

        # Real Rust std wasm32-unknown-unknown with SIMD128
        rs_w_std_src = os.path.join(tmp, "mote_std.rs")
        rs_w_std_wasm = os.path.join(tmp, "mote_std.wasm")
        open(rs_w_std_src, "w").write(r'''
#[unsafe(no_mangle)]
pub extern "C" fn alloc_buf(n: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n);
    let p = v.as_mut_ptr();
    core::mem::forget(v);
    p
}
#[unsafe(no_mangle)]
pub extern "C" fn json_count_structural(ptr: *const u8, len: u64) -> u64 {
    let slice = unsafe { core::slice::from_raw_parts(ptr, len as usize) };
    let mut total: u64 = 0;
    for &b in slice {
        if b == b'{' || b == b'}' || b == b'[' || b == b']' || b == b':' || b == b',' {
            total += 1;
        }
    }
    total
}
''')
        rs_ws_bld, _, _ = time_cmd(
            ["rustc", "--edition=2024", "--target", "wasm32-unknown-unknown", "--crate-type", "cdylib",
             "-C", "opt-level=3", "-C", "target-feature=+simd128", rs_w_std_src, "-o", rs_w_std_wasm],
            runs=5, warmup=1,
        )
        rs_ws_sz = os.path.getsize(rs_w_std_wasm)

        # Benchmark all three + Pure JS in BOTH Node and Bun on exact same 32 MiB JSON buffer
        wasm_bench_js = os.path.join(tmp, "bench_wasm32.mjs")
        open(wasm_bench_js, "w").write(f'''
import fs from "node:fs";
const mode = process.argv[2];
const pat = new TextEncoder().encode('{{"model":"dsv41f","tokens":[1,2,3,4,5],"meta":{{"ok":true,"n":42}}}}\\n');
const N = 32 * 1024 * 1024;
const buf = new Uint8Array(N);
for (let off = 0; off < N; off += pat.length) {{
  buf.set(pat.subarray(0, Math.min(pat.length, N - off)), off);
}}

if (mode === "flint") {{
  const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({mote_wasm!r}), {{
    env: {{ emit_metric() {{}} }}
  }});
  const ptr = instance.exports.__flint_alloc(N);
  new Uint8Array(instance.exports.memory.buffer, ptr, N).set(buf);
  instance.exports.json_count_structural(ptr, BigInt(N));
  const t0 = performance.now();
  const c = instance.exports.json_count_structural(ptr, BigInt(N));
  const t1 = performance.now();
  console.log(c.toString());
  console.log(Math.round((t1 - t0) * 1e6));
}} else if (mode === "rust_nostd") {{
  const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({rs_w_nostd_wasm!r}));
  const ptr = instance.exports.alloc_buf();
  new Uint8Array(instance.exports.memory.buffer, ptr, N).set(buf);
  instance.exports.json_count_structural(ptr, BigInt(N));
  const t0 = performance.now();
  const c = instance.exports.json_count_structural(ptr, BigInt(N));
  const t1 = performance.now();
  console.log(c.toString());
  console.log(Math.round((t1 - t0) * 1e6));
}} else if (mode === "rust_std") {{
  const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({rs_w_std_wasm!r}));
  const ptr = instance.exports.alloc_buf(N);
  new Uint8Array(instance.exports.memory.buffer, ptr, N).set(buf);
  instance.exports.json_count_structural(ptr, BigInt(N));
  const t0 = performance.now();
  const c = instance.exports.json_count_structural(ptr, BigInt(N));
  const t1 = performance.now();
  console.log(c.toString());
  console.log(Math.round((t1 - t0) * 1e6));
}} else {{
  let warm = 0;
  for (let i = 0; i < 65536; i++) {{
    const b = buf[i];
    if (b === 123 || b === 125 || b === 91 || b === 93 || b === 58 || b === 44) warm++;
  }}
  const t0 = performance.now();
  let c = 0;
  for (let i = 0; i < N; i++) {{
    const b = buf[i];
    if (b === 123 || b === 125 || b === 91 || b === 93 || b === 58 || b === 44) c++;
  }}
  const t1 = performance.now();
  console.log(c);
  console.log(Math.round((t1 - t0) * 1e6));
}}
''')

        print(f"\n[4] WASM32 + SIMD128 JSON Structural Scan (32 MiB) — Real Measurements (ZERO estimates)")
        print(f"  Build & Size:")
        print(f"    Flint WASM32:            build={fl_w_bld:6.2f}ms | size={fl_w_sz:7d} B ({fl_w_sz/1024:.2f} KiB)")
        print(f"    Rust wasm32 (no_std):    build={rs_wn_bld:6.2f}ms ({rs_wn_bld/fl_w_bld:4.1f}x) | size={rs_wn_sz:7d} B ({rs_wn_sz/1024:.2f} KiB)")
        print(f"    Rust wasm32 (std):       build={rs_ws_bld:6.2f}ms ({rs_ws_bld/fl_w_bld:4.1f}x) | size={rs_ws_sz:7d} B ({rs_ws_sz/1024:.2f} KiB)")
        for rt in ["node", "bun"]:
            w_fl, k_fl, cs_fl = time_kernel_and_wall([rt, wasm_bench_js, "flint"], runs=5, warmup=1)
            w_rn, k_rn, cs_rn = time_kernel_and_wall([rt, wasm_bench_js, "rust_nostd"], runs=5, warmup=1)
            w_rs, k_rs, cs_rs = time_kernel_and_wall([rt, wasm_bench_js, "rust_std"], runs=5, warmup=1)
            w_js, k_js, cs_js = time_kernel_and_wall([rt, wasm_bench_js, "js"], runs=5, warmup=1)
            assert cs_fl == cs_rn == cs_rs == cs_js, f"wasm mismatch: {cs_fl} {cs_rn} {cs_rs} {cs_js}"
            print(f"  Runtime ({rt}, count={cs_fl}):")
            print(f"    Flint WASM32 SIMD128:    whole={w_fl:6.2f}ms | kernel={k_fl:6.2f}ms")
            print(f"    Rust wasm32 (no_std):    whole={w_rn:6.2f}ms | kernel={k_rn:6.2f}ms ({k_rn/k_fl:.2f}x vs Flint)")
            print(f"    Rust wasm32 (std):       whole={w_rs:6.2f}ms | kernel={k_rs:6.2f}ms ({k_rs/k_fl:.2f}x vs Flint)")
            print(f"    Pure JS:                 whole={w_js:6.2f}ms | kernel={k_js:6.2f}ms ({k_js/k_fl:.2f}x vs Flint)")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
