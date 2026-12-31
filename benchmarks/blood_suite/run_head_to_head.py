#!/usr/bin/env python3
"""
True same-machine head-to-head benchmark suite on Apple Silicon ARM64:
  Flint (direct ARM64 Mach-O, 0 Unsafe)
    vs.
  Blood 0.0.26 (official macos-arm64 release, LLVM -O3)
    vs.
  C/C++ Reference (clang/clang++ -O3 + Homebrew simdjson, liblz4, libdeflate, libpng)

Measures on the EXACT same machine, same datasets, same interleaved rounds, with
100% bit-for-bit parity assertions across all three compilers:
  1. Cold release build time (fresh --db for Blood, --no-cache for Flint, clang/clang++ -O3)
  2. Cold check, warm no-op, and warm 1-line semantic edit build times (Flint vs Blood)
  3. Interleaved runtime (2 warmups + 7 timed rounds, median wall ms)
  4. Emitted standalone binary sizes

Output JSON saved to /tmp/blood_h2h_m3.json
"""

import json
import os
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
FLINT = str(SUITE_DIR.parents[1] / "target/release/flint")
BLOOD = "/tmp/blood_toolchain/bin/blood"
BLOOD_ENV = dict(os.environ, BLOOD_HOME="/tmp/blood_toolchain")
BLOOD_BENCH = Path("/tmp/blood-benchmarks/benches")
BLOOD_WS = Path("/tmp/blood_m3_ws")
DATA = Path("/tmp/blood_bench_data")
C_BIN = Path("/tmp/blood_bench_bin")
H2H_BIN = Path("/tmp/blood_h2h_bin")

WARMUP = 2
RUNS = 7


def time_fn_ms(fn, runs=3):
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)


def build_flint_cold(fl_file: str, out_bin: Path, runs=5):
    def once():
        subprocess.run(
            [FLINT, "build", "--no-cache", str(SUITE_DIR / fl_file), "-o", str(out_bin)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
        )
    ms = time_fn_ms(once, runs=runs)
    return ms, out_bin.stat().st_size


def build_blood_cold(cwd: Path, entry: str | None, out_bin: Path, runs=3):
    db_tmp = Path("/tmp/blood_h2h_cold_db")
    def once():
        shutil.rmtree(db_tmp, ignore_errors=True)
        cmd = [BLOOD, "--db", str(db_tmp), "build"]
        if entry:
            cmd.append(entry)
        cmd += ["--release", "-o", str(out_bin)]
        subprocess.run(cmd, cwd=cwd, env=BLOOD_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    ms = time_fn_ms(once, runs=runs)
    shutil.rmtree(db_tmp, ignore_errors=True)
    return ms, out_bin.stat().st_size


def bench_three(cmds: dict[str, list[str]], warmup=WARMUP, runs=RUNS):
    """Interleaved 3-way timing with rotated order across rounds."""
    keys = list(cmds.keys())
    for _ in range(warmup):
        for k in keys:
            subprocess.run(cmds[k], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    times = {k: [] for k in keys}
    outs = {}
    for r in range(runs):
        rot = keys[r % len(keys):] + keys[:r % len(keys)]
        for k in rot:
            t0 = time.perf_counter()
            p = subprocess.run(cmds[k], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
            times[k].append((time.perf_counter() - t0) * 1000.0)
            outs[k] = p.stdout.strip()
    return {k: statistics.median(v) for k, v in times.items()}, outs


def measure_edit_workflows():
    """Measure cold check, warm no-op build, and warm 1-line semantic edit on fannkuch-redux."""
    work = Path("/tmp/blood_h2h_edit")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    # Copy Blood fannkuch
    bdir = work / "blood_fk"
    shutil.copytree(BLOOD_BENCH / "clbg-kernels/fannkuch-redux", bdir)
    bdb = work / "bdb"
    bout = work / "bout"

    # Copy Flint fannkuch
    fdir = work / "flint_fk"
    fdir.mkdir()
    fsrc = fdir / "fannkuch.fl"
    shutil.copy2(SUITE_DIR / "clbg_fannkuch.fl", fsrc)
    fout = work / "fout"

    # 1. Cold check
    def b_cold_check():
        shutil.rmtree(bdb, ignore_errors=True)
        subprocess.run([BLOOD, "--db", str(bdb), "check"], cwd=bdir, env=BLOOD_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    def f_cold_check():
        subprocess.run([FLINT, "check", "--no-cache", str(fsrc)], cwd=fdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)

    blood_cold_check = time_fn_ms(b_cold_check, runs=3)
    flint_cold_check = time_fn_ms(f_cold_check, runs=5)

    # Prime warm caches with 1 release build
    shutil.rmtree(bdb, ignore_errors=True)
    subprocess.run([BLOOD, "--db", str(bdb), "build", "--release", "-o", str(bout)], cwd=bdir, env=BLOOD_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    subprocess.run([FLINT, "build", str(fsrc), "-o", str(fout)], cwd=fdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)

    # 2. Warm no-op build
    blood_warm_noop = time_fn_ms(
        lambda: subprocess.run([BLOOD, "--db", str(bdb), "build", "--release", "-o", str(bout)], cwd=bdir, env=BLOOD_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True),
        runs=5,
    )
    flint_warm_noop = time_fn_ms(
        lambda: subprocess.run([FLINT, "build", str(fsrc), "-o", str(fout)], cwd=fdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True),
        runs=5,
    )

    # 3. Warm 1-line semantic edit (toggle a constant and rebuild)
    bmain = bdir / "main.blood"
    btxt_orig = bmain.read_text()
    ftxt_orig = fsrc.read_text()

    b_edit_times = []
    for i in range(3):
        bmain.write_text(btxt_orig + f"\nfn _touch_{i}() -> i64 {{ {i + 1} }}\n")
        t0 = time.perf_counter()
        subprocess.run([BLOOD, "--db", str(bdb), "build", "--release", "-o", str(bout)], cwd=bdir, env=BLOOD_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        b_edit_times.append((time.perf_counter() - t0) * 1000.0)

    f_edit_times = []
    for i in range(5):
        fsrc.write_text(ftxt_orig + f"\nfn _touch_{i}() -> u64 {{ {i + 1} }}\n")
        t0 = time.perf_counter()
        subprocess.run([FLINT, "build", str(fsrc), "-o", str(fout)], cwd=fdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        f_edit_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "blood_cold_check_ms": round(blood_cold_check, 2),
        "flint_cold_check_ms": round(flint_cold_check, 2),
        "blood_warm_noop_ms": round(blood_warm_noop, 2),
        "flint_warm_noop_ms": round(flint_warm_noop, 2),
        "blood_warm_edit_ms": round(statistics.median(b_edit_times), 2),
        "flint_warm_edit_ms": round(statistics.median(f_edit_times), 2),
    }


def main():
    H2H_BIN.mkdir(parents=True, exist_ok=True)
    rows = []

    print("Measuring edit/check workflows (Flint vs Blood 0.0.26 on M3 Ultra)...", flush=True)
    workflows = measure_edit_workflows()
    print("Workflows:", json.dumps(workflows, indent=2), flush=True)

    # 1. fannkuch-redux (N=10, Strict 1:1)
    print("1/8 fannkuch-redux...", flush=True)
    fb_ms, fb_sz = build_flint_cold("clbg_fannkuch.fl", H2H_BIN / "flint_fk")
    bb_ms, bb_sz = build_blood_cold(BLOOD_BENCH / "clbg-kernels/fannkuch-redux", None, H2H_BIN / "blood_fk")
    cb_ms = time_fn_ms(lambda: subprocess.run(["clang", "-O3", str(BLOOD_BENCH / "clbg-kernels/fannkuch-redux/c/main.c"), "-o", str(H2H_BIN / "c_fk")], check=True), runs=5)
    t, o = bench_three({
        "flint": [str(H2H_BIN / "flint_fk")],
        "blood": [str(H2H_BIN / "blood_fk"), "10"],
        "c": [str(H2H_BIN / "c_fk"), "10"],
    })
    assert "73196" in o["flint"] and "73196" in o["blood"] and "73196" in o["c"], o
    rows.append({
        "id": "fannkuch", "label": "fannkuch-redux (N=10)", "sub": "Strict 1:1 vs clang -O3",
        "flint_build_ms": round(fb_ms, 2), "blood_build_ms": round(bb_ms, 2), "c_build_ms": round(cb_ms, 2),
        "flint_wall_ms": round(t["flint"], 2), "blood_wall_ms": round(t["blood"], 2), "c_wall_ms": round(t["c"], 2),
        "flint_bin_kb": round(fb_sz / 1024, 1), "blood_bin_kb": round(bb_sz / 1024, 1),
    })

    # 2. binary-trees-arena (N=16, flat arena vs C arena)
    print("2/8 binary-trees-arena...", flush=True)
    fb_ms, fb_sz = build_flint_cold("clbg_binary_trees.fl", H2H_BIN / "flint_bt")
    bb_ms, bb_sz = build_blood_cold(BLOOD_BENCH / "clbg-kernels/binary-trees-arena", None, H2H_BIN / "blood_bta")
    cb_ms = time_fn_ms(lambda: subprocess.run(["clang", "-O3", str(BLOOD_BENCH / "clbg-kernels/binary-trees-arena/c_arena.c"), "-o", str(H2H_BIN / "c_bta")], check=True), runs=5)
    t, o = bench_three({
        "flint": [str(H2H_BIN / "flint_bt")],
        "blood": [str(H2H_BIN / "blood_bta"), "16"],
        "c": [str(H2H_BIN / "c_bta"), "16"],
    })
    assert "262143" in o["flint"] and "262143" in o["blood"] and "262143" in o["c"], o
    rows.append({
        "id": "btrees_arena", "label": "binary-trees (arena)", "sub": "N=16 vs C flat arena",
        "flint_build_ms": round(fb_ms, 2), "blood_build_ms": round(bb_ms, 2), "c_build_ms": round(cb_ms, 2),
        "flint_wall_ms": round(t["flint"], 2), "blood_wall_ms": round(t["blood"], 2), "c_wall_ms": round(t["c"], 2),
        "flint_bin_kb": round(fb_sz / 1024, 1), "blood_bin_kb": round(bb_sz / 1024, 1),
    })

    # 3. binary-trees (N=16, slab/malloc)
    print("3/8 binary-trees (malloc/slab)...", flush=True)
    bb_m_ms, bb_m_sz = build_blood_cold(BLOOD_BENCH / "clbg-kernels/binary-trees", None, H2H_BIN / "blood_bt")
    cb_m_ms = time_fn_ms(lambda: subprocess.run(["clang", "-O3", str(BLOOD_BENCH / "clbg-kernels/binary-trees/c/main.c"), "-o", str(H2H_BIN / "c_bt")], check=True), runs=5)
    t, o = bench_three({
        "flint": [str(H2H_BIN / "flint_bt")],
        "blood": [str(H2H_BIN / "blood_bt"), "16"],
        "c": [str(H2H_BIN / "c_bt"), "16"],
    })
    assert "262143" in o["flint"] and "262143" in o["blood"] and "262143" in o["c"], o
    rows.append({
        "id": "btrees_malloc", "label": "binary-trees (vs malloc)", "sub": "Flint arena / Blood slab vs C",
        "flint_build_ms": round(fb_ms, 2), "blood_build_ms": round(bb_m_ms, 2), "c_build_ms": round(cb_m_ms, 2),
        "flint_wall_ms": round(t["flint"], 2), "blood_wall_ms": round(t["blood"], 2), "c_wall_ms": round(t["c"], 2),
        "flint_bin_kb": round(fb_sz / 1024, 1), "blood_bin_kb": round(bb_m_sz / 1024, 1),
    })

    # 4 & 5. JSON pull (gsoc-2018 & citm_catalog vs simdjson ARM64 NEON)
    print("4/8 json gsoc-2018 + 5/8 citm_catalog...", flush=True)
    fb_ms, fb_sz = build_flint_cold("json_pull.fl", H2H_BIN / "flint_json")
    bb_ms, bb_sz = build_blood_cold(BLOOD_WS / "json", "bench_json.main", H2H_BIN / "blood_json", runs=3)
    cb_ms = time_fn_ms(lambda: subprocess.run([
        "clang++", "-O3", "-std=c++20", "-I/opt/homebrew/include", "-L/opt/homebrew/lib",
        str(BLOOD_BENCH / "json/cpp/simdjson_bench.cpp"), "-lsimdjson", "-o", str(H2H_BIN / "c_simdjson")
    ], check=True), runs=3)

    t, o = bench_three({
        "flint": [str(H2H_BIN / "flint_json"), str(DATA / "json/gsoc-2018.json"), "20"],
        "blood": [str(H2H_BIN / "blood_json"), "pull", str(DATA / "json/gsoc-2018.json"), "20"],
        "c": [str(H2H_BIN / "c_simdjson"), "ondemand-reuse", str(DATA / "json/gsoc-2018.json"), "20"],
    })
    assert str(int("72a446b7a888b1d0", 16)) in o["flint"] and "72a446b7a888b1d0" in o["blood"] and "72a446b7a888b1d0" in o["c"], o
    rows.append({
        "id": "json_gsoc", "label": "JSON gsoc-2018", "sub": "3.2 MB × 20 vs simdjson",
        "flint_build_ms": round(fb_ms, 2), "blood_build_ms": round(bb_ms, 2), "c_build_ms": round(cb_ms, 2),
        "flint_wall_ms": round(t["flint"], 2), "blood_wall_ms": round(t["blood"], 2), "c_wall_ms": round(t["c"], 2),
        "flint_bin_kb": round(fb_sz / 1024, 1), "blood_bin_kb": round(bb_sz / 1024, 1),
    })

    t, o = bench_three({
        "flint": [str(H2H_BIN / "flint_json"), str(DATA / "json/citm_catalog.json"), "30"],
        "blood": [str(H2H_BIN / "blood_json"), "pull", str(DATA / "json/citm_catalog.json"), "30"],
        "c": [str(H2H_BIN / "c_simdjson"), "ondemand-reuse", str(DATA / "json/citm_catalog.json"), "30"],
    })
    assert str(int("1288ee3563fc9942", 16)) in o["flint"] and "1288ee3563fc9942" in o["blood"] and "1288ee3563fc9942" in o["c"], o
    rows.append({
        "id": "json_citm", "label": "JSON citm_catalog", "sub": "1.6 MB × 30 vs simdjson",
        "flint_build_ms": round(fb_ms, 2), "blood_build_ms": round(bb_ms, 2), "c_build_ms": round(cb_ms, 2),
        "flint_wall_ms": round(t["flint"], 2), "blood_wall_ms": round(t["blood"], 2), "c_wall_ms": round(t["c"], 2),
        "flint_bin_kb": round(fb_sz / 1024, 1), "blood_bin_kb": round(bb_sz / 1024, 1),
    })

    # 6. LZ4 block decompress (6.17 MB x 20 = 123 MB)
    print("6/8 lz4 block decompress...", flush=True)
    fb_ms, fb_sz = build_flint_cold("lz4_decompress.fl", H2H_BIN / "flint_lz4")
    bb_ms, bb_sz = build_blood_cold(BLOOD_WS / "lz4", "lz4bench.main", H2H_BIN / "blood_lz4", runs=3)
    cb_ms = time_fn_ms(lambda: subprocess.run([
        "clang", "-O3", "-I/opt/homebrew/include", "-L/opt/homebrew/lib",
        str(BLOOD_BENCH / "lz4/c/main.c"), "-llz4", "-o", str(H2H_BIN / "c_lz4")
    ], check=True), runs=5)
    t, o = bench_three({
        "flint": [str(H2H_BIN / "flint_lz4"), str(DATA / "lz4/cb0.lz4b"), "20"],
        "blood": [str(H2H_BIN / "blood_lz4"), "bd_pre", "20", str(DATA / "lz4"), str(DATA / "corpus_real.bin")],
        "c": [str(H2H_BIN / "c_lz4"), "bd_pre", "20", str(DATA / "lz4"), str(DATA / "corpus_real.bin")],
    })
    assert str(int("1950c8703a7213c3", 16)) in o["flint"] and "1950c8703a7213c3" in o["blood"] and "1950c8703a7213c3" in o["c"], o
    rows.append({
        "id": "lz4", "label": "LZ4 decompress", "sub": "123 MB block vs liblz4",
        "flint_build_ms": round(fb_ms, 2), "blood_build_ms": round(bb_ms, 2), "c_build_ms": round(cb_ms, 2),
        "flint_wall_ms": round(t["flint"], 2), "blood_wall_ms": round(t["blood"], 2), "c_wall_ms": round(t["c"], 2),
        "flint_bin_kb": round(fb_sz / 1024, 1), "blood_bin_kb": round(bb_sz / 1024, 1),
    })

    # 7. Zlib DEFLATE decompress (6.17 MB x 10 + Adler-32)
    print("7/8 zlib DEFLATE decompress...", flush=True)
    fb_ms, fb_sz = build_flint_cold("zlib_decompress.fl", H2H_BIN / "flint_zlib")
    bb_ms, bb_sz = build_blood_cold(BLOOD_BENCH / "zlib/blood", "zdriver.main", H2H_BIN / "blood_zlib", runs=3)
    cb_ms = time_fn_ms(lambda: subprocess.run([
        "clang", "-O3", "-I/opt/homebrew/include", "-L/opt/homebrew/lib",
        str(BLOOD_BENCH / "zlib/c/main.c"), "-ldeflate", "-o", str(H2H_BIN / "c_zlib")
    ], check=True), runs=5)
    t, o = bench_three({
        "flint": [str(H2H_BIN / "flint_zlib"), str(DATA / "zlib/in0.zz"), "10"],
        "blood": [str(H2H_BIN / "blood_zlib"), "zd", "10", "6", str(DATA / "zlib"), str(DATA / "corpus_real.bin")],
        "c": [str(H2H_BIN / "c_zlib"), "zd", "10", "6", str(DATA / "zlib"), str(DATA / "corpus_real.bin")],
    })
    assert str(int("1950c8703a7213c3", 16)) in o["flint"] and "1950c8703a7213c3" in o["blood"] and "1950c8703a7213c3" in o["c"], o
    rows.append({
        "id": "zlib", "label": "zlib DEFLATE", "sub": "62 MB + Adler32 vs libdeflate",
        "flint_build_ms": round(fb_ms, 2), "blood_build_ms": round(bb_ms, 2), "c_build_ms": round(cb_ms, 2),
        "flint_wall_ms": round(t["flint"], 2), "blood_wall_ms": round(t["blood"], 2), "c_wall_ms": round(t["c"], 2),
        "flint_bin_kb": round(fb_sz / 1024, 1), "blood_bin_kb": round(bb_sz / 1024, 1),
    })

    # 8 & 9. 4K PNG Decode (photo_4k & ui_4k x 5 vs libpng 1.6 NEON)
    print("8/8 4K PNG decode (photo + ui)...", flush=True)
    fb_ms, fb_sz = build_flint_cold("png_decode.fl", H2H_BIN / "flint_png")
    bb_ms, bb_sz = build_blood_cold(BLOOD_WS / "image", "imgbench.main", H2H_BIN / "blood_png", runs=3)
    cb_ms = time_fn_ms(lambda: subprocess.run([
        "clang", "-O3", "-I/opt/homebrew/include", "-L/opt/homebrew/lib",
        str(BLOOD_BENCH / "image/c/main.c"), "-lpng", "-ljpeg", "-lwebp", "-lm", "-o", str(H2H_BIN / "c_png")
    ], check=True), runs=5)

    for tag, fname, want_fnv in [
        ("png_photo", "photo_4k.png", "47707eb564e2c3aa"),
        ("png_ui", "ui_4k.png", "a37ea840e3f80825"),
    ]:
        t, o = bench_three({
            "flint": [str(H2H_BIN / "flint_png"), str(DATA / "img" / fname), "5"],
            "blood": [str(H2H_BIN / "blood_png"), "dec", "5", "-", str(DATA / "img" / fname)],
            "c": [str(H2H_BIN / "c_png"), "dec", "5", "-", str(DATA / "img" / fname)],
        })
        assert str(int(want_fnv, 16)) in o["flint"] and want_fnv in o["blood"] and want_fnv in o["c"], o
        rows.append({
            "id": tag,
            "label": "4K PNG (photo)" if tag == "png_photo" else "4K PNG (UI)",
            "sub": "3840×2160 × 5 vs libpng NEON",
            "flint_build_ms": round(fb_ms, 2), "blood_build_ms": round(bb_ms, 2), "c_build_ms": round(cb_ms, 2),
            "flint_wall_ms": round(t["flint"], 2), "blood_wall_ms": round(t["blood"], 2), "c_wall_ms": round(t["c"], 2),
            "flint_bin_kb": round(fb_sz / 1024, 1), "blood_bin_kb": round(bb_sz / 1024, 1),
        })

    out = {"host": "Apple M3 Ultra (28-core ARM64, macOS)", "blood_version": "0.0.26", "workflows": workflows, "rows": rows}
    Path("/tmp/blood_h2h_m3.json").write_text(json.dumps(out, indent=2))

    print("\n=== HEAD-TO-HEAD APPLE M3 ULTRA RESULTS (EXACT SAME MACHINE, 100% BIT-EXACT PARITY) ===")
    print(f"{'Workload':24s} | {'Flint Bld':>9s} {'Blood Bld':>10s} {'Bld Spd':>8s} | {'Flint Run':>9s} {'Blood Run':>9s} {'C/C++ Run':>9s} | {'F vs B':>7s} {'F vs C':>7s} {'B vs C':>7s}")
    print("-" * 116)
    for r in rows:
        bsp = r["blood_build_ms"] / r["flint_build_ms"]
        f_vs_b = r["blood_wall_ms"] / r["flint_wall_ms"]
        f_vs_c = r["c_wall_ms"] / r["flint_wall_ms"]
        b_vs_c = r["c_wall_ms"] / r["blood_wall_ms"]
        print(
            f"{r['label']:24s} | {r['flint_build_ms']:7.2f}ms {r['blood_build_ms']:8.1f}ms {bsp:7.0f}x | "
            f"{r['flint_wall_ms']:7.2f}ms {r['blood_wall_ms']:7.2f}ms {r['c_wall_ms']:7.2f}ms | "
            f"{f_vs_b:6.2f}x {f_vs_c:6.2f}x {b_vs_c:6.2f}x"
        )


if __name__ == "__main__":
    main()
