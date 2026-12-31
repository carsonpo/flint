#!/usr/bin/env python3
"""
Apples-to-apples Blood Benchmarks Suite runner for Flint on Apple Silicon ARM64.
Compares 100% memory-safe (`0` Unsafe) Flint programs in this directory against
the exact C/C++ reference implementations from https://github.com/anomalyco/blood-benchmarks
(cloned in /tmp/blood-benchmarks) compiled with clang/clang++ -O3 and linked against
real Homebrew C/C++ libraries (liblz4 1.10.0, libdeflate, libpng 1.6, simdjson ARM64).

Measures:
  1. Cold compile time (median of 5 runs: `flint build --no-cache` vs `clang/clang++ -O3`)
  2. Strict bit-for-bit parity verification before any timing is accepted
  3. Runtime (interleaved ABBA warmup + 7 trials, reporting median wall ms + Flint kernel ms)
  4. Static / runtime-guarded bounds audit & `unsafe blocks: 0` verification
"""

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
FLINT = str(SUITE_DIR.parents[1] / "target/release/flint")
BLOOD_REPO = Path("/tmp/blood-benchmarks")
DATA_DIR = Path("/tmp/blood_bench_data")
BIN_DIR = Path("/tmp/blood_bench_bin")
BUILD_RUNS = 5
WARMUP_RUNS = 2
TIMED_RUNS = 7

BOUNDS_RE = re.compile(
    r"\((\d+) bytes, (\d+) bytes code, static bounds: (\d+), runtime-guarded: (\d+), unsafe blocks: (\d+)\)"
)


def time_cmd_ms(cmd, runs=BUILD_RUNS):
    ts = []
    last_out = ""
    for _ in range(runs):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
        ts.append((time.perf_counter() - t0) * 1000.0)
        last_out = res.stdout.strip()
    return statistics.median(ts), last_out


def build_flint(fl_name, out_path):
    cmd = [FLINT, "build", "--no-cache", str(SUITE_DIR / fl_name), "-o", str(out_path)]
    med_ms, out = time_cmd_ms(cmd, runs=BUILD_RUNS)
    m = BOUNDS_RE.search(out)
    assert m, f"Could not parse flint build output: {out}"
    bin_bytes, code_bytes, static_b, runtime_b, unsafe_b = map(int, m.groups())
    assert unsafe_b == 0, f"FORBIDDEN: {fl_name} has {unsafe_b} unsafe blocks!"
    return {
        "build_ms": med_ms,
        "bin_bytes": bin_bytes,
        "code_bytes": code_bytes,
        "static_bounds": static_b,
        "runtime_bounds": runtime_b,
        "unsafe_blocks": unsafe_b,
    }


def bench_abba(cmd_a, cmd_b, warmup=WARMUP_RUNS, runs=TIMED_RUNS):
    """Interleaved ABBA timing to eliminate thermal/load drift."""
    for _ in range(warmup):
        subprocess.run(cmd_a, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        subprocess.run(cmd_b, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    ta, tb = [], []
    out_a, out_b = "", ""
    for i in range(runs):
        pair = [("a", cmd_a), ("b", cmd_b)] if (i % 2 == 0) else [("b", cmd_b), ("a", cmd_a)]
        for tag, cmd in pair:
            t0 = time.perf_counter()
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
            dt = (time.perf_counter() - t0) * 1000.0
            if tag == "a":
                ta.append(dt)
                out_a = r.stdout.strip()
            else:
                tb.append(dt)
                out_b = r.stdout.strip()
    return statistics.median(ta), statistics.median(tb), out_a, out_b


def main():
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    # ------------------------------------------------------------------
    # 1. CLBG fannkuch-redux (N=10, Strict 1:1 vs clang -O3)
    # ------------------------------------------------------------------
    c_build_ms, _ = time_cmd_ms([
        "clang", "-O3",
        str(BLOOD_REPO / "benches/clbg-kernels/fannkuch-redux/c/main.c"),
        "-o", str(BIN_DIR / "fannkuch_c"),
    ])
    f_meta = build_flint("clbg_fannkuch.fl", "/tmp/blood_flint_clbg_fannkuch")
    c_wall, f_wall, c_out, f_out = bench_abba(
        [str(BIN_DIR / "fannkuch_c"), "10"],
        ["/tmp/blood_flint_clbg_fannkuch"],
    )
    f_lines = f_out.splitlines()
    c_lines = c_out.splitlines()
    assert c_lines[0] == f_lines[0] == "73196" and "38" in c_lines[1] and f_lines[1] == "38", (c_out, f_out)
    results.append({
        "suite": "clbg-kernels",
        "workload": "fannkuch-redux (N=10, Strict 1:1)",
        "rival": "clang -O3 (C)",
        "c_build_ms": c_build_ms,
        "f_build_ms": f_meta["build_ms"],
        "c_wall_ms": c_wall,
        "f_wall_ms": f_wall,
        "f_kernel_ms": int(f_lines[2]) / 1e6,
        "blood_pub": "1.06x (x86-64)",
        "parity": "EXACT (73196, 38)",
        **f_meta,
    })

    # ------------------------------------------------------------------
    # 2. CLBG binary-trees-arena (N=16, Strict 1:1 flat arena vs clang -O3)
    # ------------------------------------------------------------------
    c_build_ms, _ = time_cmd_ms([
        "clang", "-O3",
        str(BLOOD_REPO / "benches/clbg-kernels/binary-trees-arena/c_arena.c"),
        "-o", str(BIN_DIR / "bt_arena_c"),
    ])
    f_meta = build_flint("clbg_binary_trees.fl", "/tmp/blood_flint_bt_arena")
    c_wall, f_wall, c_out, f_out = bench_abba(
        [str(BIN_DIR / "bt_arena_c"), "16"],
        ["/tmp/blood_flint_bt_arena"],
    )
    f_lines = f_out.splitlines()
    assert f_lines[0] == "262143" and f_lines[1] == "131071" and f_lines[2] == "14985902"
    assert "check: 262143" in c_out and "check: 131071" in c_out
    results.append({
        "suite": "clbg-kernels",
        "workload": "binary-trees-arena (N=16, flat arena)",
        "rival": "clang -O3 (c_arena.c)",
        "c_build_ms": c_build_ms,
        "f_build_ms": f_meta["build_ms"],
        "c_wall_ms": c_wall,
        "f_wall_ms": f_wall,
        "f_kernel_ms": int(f_lines[3]) / 1e6,
        "blood_pub": "1.09x vs malloc (x86-64)",
        "parity": "EXACT (262143, 131071, sum=14985902)",
        **f_meta,
    })

    # Also record standard malloc C binary-trees for reference
    c_malloc_wall, _, _, _ = bench_abba(
        [str(BIN_DIR / "bt_malloc_c"), "16"],
        ["/tmp/blood_flint_bt_arena"],
    )
    results.append({
        "suite": "clbg-kernels",
        "workload": "binary-trees (N=16, arena vs raw malloc)",
        "rival": "clang -O3 (malloc main.c)",
        "c_build_ms": c_build_ms,
        "f_build_ms": f_meta["build_ms"],
        "c_wall_ms": c_malloc_wall,
        "f_wall_ms": f_wall,
        "f_kernel_ms": int(f_lines[3]) / 1e6,
        "blood_pub": "1.09x (slab vs malloc)",
        "parity": "EXACT (262143, 131071)",
        **f_meta,
    })

    # ------------------------------------------------------------------
    # 3. JSON streaming (gsoc-2018.json 20x & citm_catalog.json 30x vs simdjson ARM64)
    # ------------------------------------------------------------------
    c_build_ms, _ = time_cmd_ms([
        "clang++", "-O3", "-std=c++17", "-DSIMDJSON_EXCEPTIONS=0",
        "-I/opt/homebrew/opt/simdjson/include",
        str(BLOOD_REPO / "benches/json/cpp/simdjson_bench.cpp"),
        "-L/opt/homebrew/opt/simdjson/lib", "-lsimdjson",
        "-o", str(BIN_DIR / "simdjson_c"),
    ])
    f_meta = build_flint("json_pull.fl", "/tmp/blood_flint_json_pull")
    for tag, fn, iters, bpub in [
        ("gsoc-2018.json (3.2 MB x 20)", "gsoc-2018.json", 20, "1.43x (x86-64)"),
        ("citm_catalog.json (1.6 MB x 30)", "citm_catalog.json", 30, "1.21x (x86-64)"),
    ]:
        p = str(DATA_DIR / "json" / fn)
        c_wall, f_wall, c_out, f_out = bench_abba(
            [str(BIN_DIR / "simdjson_c"), "ondemand-reuse", p, str(iters)],
            ["/tmp/blood_flint_json_pull", p, str(iters)],
        )
        vals = [int(x) for x in f_out.splitlines()]
        f_str = (
            f"iters={iters} objs={vals[0]} arrs={vals[1]} keys={vals[2]} strs={vals[3]} "
            f"nums={vals[4]} trues={vals[5]} falses={vals[6]} nulls={vals[7]} "
            f"key_bytes={vals[8]} str_bytes={vals[9]} key_hash={vals[10]:016x} "
            f"str_hash={vals[11]:016x} num_bits_sum={vals[12]:016x}"
        )
        assert c_out == f_str, f"JSON parity mismatch on {tag}:\nC: {c_out}\nF: {f_str}"
        results.append({
            "suite": "json",
            "workload": f"stream {tag}",
            "rival": "simdjson ARM64 OD-reuse (C++ -O3)",
            "c_build_ms": c_build_ms,
            "f_build_ms": f_meta["build_ms"],
            "c_wall_ms": c_wall,
            "f_wall_ms": f_wall,
            "f_kernel_ms": vals[13] / 1e6,
            "blood_pub": bpub,
            "parity": f"EXACT 13/13 (key={vals[10]:016x})",
            **f_meta,
        })

    # ------------------------------------------------------------------
    # 4. LZ4 raw block decompress (6.17 MB x 20 = 123.4 MB vs liblz4 1.10.0)
    # ------------------------------------------------------------------
    c_build_ms, _ = time_cmd_ms([
        "clang", "-O3", "-DNDEBUG",
        "-I/opt/homebrew/opt/lz4/include",
        str(BLOOD_REPO / "benches/lz4/c/main.c"),
        "-L/opt/homebrew/opt/lz4/lib", "-llz4",
        "-o", str(BIN_DIR / "lz4_c"),
    ])
    f_meta = build_flint("lz4_decompress.fl", "/tmp/blood_flint_lz4_dec")
    c_wall, f_wall, c_out, f_out = bench_abba(
        [str(BIN_DIR / "lz4_c"), "bd_pre", "20", str(DATA_DIR / "lz4"), str(DATA_DIR / "corpus_real.bin")],
        ["/tmp/blood_flint_lz4_dec", str(DATA_DIR / "lz4/cb0.lz4b"), "20"],
    )
    f_lines = f_out.splitlines()
    got_fnv = f"{int(f_lines[1]):016x}"
    assert f"out={f_lines[0]} fnv={got_fnv}" in c_out, (c_out, f_out)
    results.append({
        "suite": "lz4",
        "workload": "block decompress (6.17 MB x 20 = 123 MB)",
        "rival": "liblz4 1.10.0 (C -O3)",
        "c_build_ms": c_build_ms,
        "f_build_ms": f_meta["build_ms"],
        "c_wall_ms": c_wall,
        "f_wall_ms": f_wall,
        "f_kernel_ms": int(f_lines[2]) / 1e6,
        "blood_pub": "0.94x (x86-64)",
        "parity": f"EXACT ({got_fnv})",
        **f_meta,
    })

    # ------------------------------------------------------------------
    # 5. zlib / DEFLATE decompress (6.17 MB x 10 = 61.7 MB vs libdeflate)
    # ------------------------------------------------------------------
    c_build_ms, _ = time_cmd_ms([
        "clang", "-O3", "-DNDEBUG",
        "-I/opt/homebrew/opt/libdeflate/include",
        str(BLOOD_REPO / "benches/zlib/c/main.c"),
        "-L/opt/homebrew/opt/libdeflate/lib", "-ldeflate",
        "-o", str(BIN_DIR / "zlib_c"),
    ])
    f_meta = build_flint("zlib_decompress.fl", "/tmp/blood_flint_zlib_dec")
    c_wall, f_wall, c_out, f_out = bench_abba(
        [str(BIN_DIR / "zlib_c"), "zd", "10", "6", str(DATA_DIR / "zlib"), str(DATA_DIR / "corpus_real.bin")],
        ["/tmp/blood_flint_zlib_dec", str(DATA_DIR / "zlib/in0.zz"), "10"],
    )
    f_lines = f_out.splitlines()
    got_fnv = f"{int(f_lines[1]):016x}"
    assert f"out={f_lines[0]} fnv={got_fnv}" in c_out, (c_out, f_out)
    results.append({
        "suite": "zlib",
        "workload": "zlib/DEFLATE decompress (6.17 MB x 10 + Adler32)",
        "rival": "libdeflate ARM64 (C -O3)",
        "c_build_ms": c_build_ms,
        "f_build_ms": f_meta["build_ms"],
        "c_wall_ms": c_wall,
        "f_wall_ms": f_wall,
        "f_kernel_ms": int(f_lines[2]) / 1e6,
        "blood_pub": "1.27x (x86-64-v3)",
        "parity": f"EXACT ({got_fnv})",
        **f_meta,
    })

    # ------------------------------------------------------------------
    # 6. image: 4K PNG decode (photo_4k & ui_4k x 5 vs libpng 1.6 NEON)
    # ------------------------------------------------------------------
    c_build_ms, _ = time_cmd_ms([
        "clang", "-O3", "-DNDEBUG",
        "-I/opt/homebrew/opt/libpng/include",
        "-I/opt/homebrew/opt/jpeg-turbo/include",
        "-I/opt/homebrew/opt/webp/include",
        str(BLOOD_REPO / "benches/image/c/main.c"),
        "-L/opt/homebrew/opt/libpng/lib",
        "-L/opt/homebrew/opt/jpeg-turbo/lib",
        "-L/opt/homebrew/opt/webp/lib",
        "-lpng", "-ljpeg", "-lwebp", "-lm",
        "-o", str(BIN_DIR / "img_c"),
    ])
    f_meta = build_flint("png_decode.fl", "/tmp/blood_flint_png_dec")
    for tag, fn, bpub in [
        ("PNG dec photo 4K (3840x2160 x 5)", "photo_4k.png", "3.24x (x86-64)"),
        ("PNG dec UI 4K (3840x2160 x 5)", "ui_4k.png", "4.35x (x86-64)"),
    ]:
        p = str(DATA_DIR / "img" / fn)
        c_wall, f_wall, c_out, f_out = bench_abba(
            [str(BIN_DIR / "img_c"), "dec", "5", "-", p],
            ["/tmp/blood_flint_png_dec", p, "5"],
        )
        f_lines = f_out.splitlines()
        got_fnv = f"{int(f_lines[3]):016x}"
        assert f"w={f_lines[0]} h={f_lines[1]} bytes={f_lines[2]} fnv={got_fnv}" in c_out, (c_out, f_out)
        results.append({
            "suite": "image",
            "workload": tag,
            "rival": "libpng 1.6 NEON (C -O3)",
            "c_build_ms": c_build_ms,
            "f_build_ms": f_meta["build_ms"],
            "c_wall_ms": c_wall,
            "f_wall_ms": f_wall,
            "f_kernel_ms": int(f_lines[4]) / 1e6,
            "blood_pub": bpub,
            "parity": f"EXACT maxd=0 ({got_fnv})",
            **f_meta,
        })

    # ------------------------------------------------------------------
    # 7. grep: 104.85 MB single-file literal search ("Sherlock Holmes")
    # ------------------------------------------------------------------
    c_build_ms, _ = time_cmd_ms([
        "clang", "-O3", "/tmp/blood_bench_grep.c", "-lpthread",
        "-o", str(BIN_DIR / "grep_c"),
    ])
    f_meta = build_flint("grep_literal.fl", "/tmp/blood_flint_grep")
    corpus = str(DATA_DIR / "subs_100mb.txt")
    for thr in ["1", "8"]:
        c_wall, f_wall, c_out, f_out = bench_abba(
            [str(BIN_DIR / "grep_c"), corpus, thr],
            ["/tmp/blood_flint_grep", corpus, thr],
        )
        c_lines = c_out.splitlines()
        f_lines = f_out.splitlines()
        assert c_lines[0] == f_lines[0] == "829", (c_out, f_out)
        results.append({
            "suite": "grep",
            "workload": f"literal search 104.9 MB ({thr}T)",
            "rival": f"C memchr+pthreads {thr}T (-O3)",
            "c_build_ms": c_build_ms,
            "f_build_ms": f_meta["build_ms"],
            "c_wall_ms": c_wall,
            "f_wall_ms": f_wall,
            "f_kernel_ms": int(f_lines[1]) / 1e6,
            "blood_pub": "pending (no receipt)",
            "parity": "EXACT (829 lines)",
            **f_meta,
        })

    # Also measure macOS /usr/bin/grep -cF once for reference
    grep_sys_wall, _, g_out, _ = bench_abba(
        ["/usr/bin/grep", "-cF", "Sherlock Holmes", corpus],
        ["/tmp/blood_flint_grep", corpus, "8"],
        warmup=1, runs=5,
    )
    assert g_out.strip() == "829"
    results.append({
        "suite": "grep",
        "workload": "literal search 104.9 MB (8T vs /usr/bin/grep)",
        "rival": "macOS /usr/bin/grep -cF",
        "c_build_ms": 0.0,
        "f_build_ms": f_meta["build_ms"],
        "c_wall_ms": grep_sys_wall,
        "f_wall_ms": results[-1]["f_wall_ms"],
        "f_kernel_ms": results[-1]["f_kernel_ms"],
        "blood_pub": "pending (no receipt)",
        "parity": "EXACT (829 lines)",
        **f_meta,
    })

    # Print formatted table
    print("\n| Suite | Workload | Rival | C/C++ Build | Flint Build | Build Speedup | Rival Wall | Flint Wall | Flint Kernel | Speedup (Wall / Kernel) | Blood Pub. Claim | Bounds (S/R/U) | Parity |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for r in results:
        b_sp = f"{r['c_build_ms']/r['f_build_ms']:.0f}x" if r["c_build_ms"] > 0 else "—"
        cb = f"{r['c_build_ms']:.1f} ms" if r["c_build_ms"] > 0 else "prebuilt"
        w_ratio = r["c_wall_ms"] / r["f_wall_ms"]
        k_ratio = r["c_wall_ms"] / r["f_kernel_ms"]
        bstr = f"{r['static_bounds']}/{r['runtime_bounds']}/{r['unsafe_blocks']}"
        print(
            f"| {r['suite']} | {r['workload']} | {r['rival']} | {cb} | {r['f_build_ms']:.2f} ms | {b_sp} "
            f"| {r['c_wall_ms']:.2f} ms | {r['f_wall_ms']:.2f} ms | {r['f_kernel_ms']:.2f} ms "
            f"| **{w_ratio:.2f}x** / {k_ratio:.2f}x | {r['blood_pub']} | {bstr} | {r['parity']} |"
        )

    out_json = Path("/tmp/blood_bench_results.json")
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full JSON results to {out_json}")


if __name__ == "__main__":
    main()
