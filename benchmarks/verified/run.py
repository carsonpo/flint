#!/usr/bin/env python3
"""Compares the proven Flint code with the usual alternatives. One program runs at a time.

    cargo build --release
    python3 benchmarks/verified/run.py loaders
    python3 benchmarks/verified/run.py simd
    python3 benchmarks/verified/run.py simd --host USER@HOST    # x86-64 Linux, with cargo
    python3 benchmarks/verified/run.py loaders --host USER@HOST

`loaders` downloads the headers of 5 Safetensors files and 1 GGUF file from Hugging Face. It makes
files of the correct size, but the tensor data is empty: a program that opens a file does not read it.
Optional comparisons: `safetensors` and `gguf` (Python packages), and llama.cpp. For llama.cpp, set
GGML_BASE to the path of its libggml-base library.
"""

import argparse
import ctypes
import json
import mmap
import os
import statistics
import struct
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WORK = os.path.join(REPO, "target", "bench-verified")
FLINT = os.environ.get("FLINT_BIN", os.path.join(REPO, "target", "release", "flint"))
HF = "https://huggingface.co/"
MODELS = {
    "Qwen3-8B, part 1": "Qwen/Qwen3-8B/resolve/main/model-00001-of-00005.safetensors",
    "GPT-2": "openai-community/gpt2/resolve/main/model.safetensors",
    "BGE large": "BAAI/bge-large-en-v1.5/resolve/main/model.safetensors",
    "Qwen3-30B-A3B, part 1": "Qwen/Qwen3-30B-A3B/resolve/main/model-00001-of-00016.safetensors",
    "SDXL UNet": "stabilityai/stable-diffusion-xl-base-1.0/resolve/main/unet/diffusion_pytorch_model.fp16.safetensors",
    "Qwen3-8B Q4_K_M": "Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
}
RUNS = 11


def fetch(url, first, last):
    req = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}", "User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(), int(r.headers["Content-Range"].split("/")[1])


def model(name, url):
    path = os.path.join(WORK, name.replace(" ", "_").replace(",", "") + os.path.splitext(url)[1])
    if not os.path.exists(path):
        if url.endswith(".gguf"):
            head, size = fetch(HF + url, 0, 16 * 2**20 - 1)
        else:
            n, _ = fetch(HF + url, 0, 7)
            body, size = fetch(HF + url, 8, 7 + struct.unpack("<Q", n)[0])
            head = n + body
        with open(path + ".part", "wb") as f:
            f.write(head)
            f.truncate(size)
        os.replace(path + ".part", path)
    return path


def ints(*cmd):
    return [int(x) for x in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()]


def median_runs(*cmd):
    return [statistics.median(c) for c in zip(*(ints(*cmd) for _ in range(RUNS)))]


def time_python(f, seconds=0.4):
    f()
    times, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end or len(times) < 5:
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e6


def flint_build(src, out, *flags):
    subprocess.run([FLINT, "build", os.path.join(HERE, src), "-o", out, *flags], check=True, stdout=subprocess.DEVNULL)


def llama_open(path):
    lib = ctypes.CDLL(os.environ["GGML_BASE"])

    class Params(ctypes.Structure):
        _fields_ = [("no_alloc", ctypes.c_bool), ("ctx", ctypes.c_void_p)]

    lib.gguf_init_from_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t, Params]
    lib.gguf_init_from_buffer.restype = ctypes.c_void_p
    lib.gguf_free.argtypes = [ctypes.c_void_p]
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    first = ctypes.c_char.from_buffer(m)  # Keeps the map open while `run` is in use.

    def run():
        h = lib.gguf_init_from_buffer(ctypes.addressof(first), size, Params(True, None))
        assert h
        lib.gguf_free(h)

    return run


def loaders(only):
    flint_build("bench_loaders.fl", os.path.join(WORK, "flint_loaders"))
    rust = rust_build()
    api = os.path.join(WORK, "vw_native.py")
    subprocess.run([FLINT, "build", "--emit", "py", os.path.join(REPO, "packages/verified_weights/py_api.fl"), "-o", api], check=True, stdout=subprocess.DEVNULL)
    sys.path[:0] = [WORK, os.path.join(REPO, "packages", "verified_weights")]
    import loader
    import vw_native

    rows = []
    for name, url in MODELS.items():
        if only not in name:
            continue
        path = model(name, url)
        n, whole, parse = median_runs(os.path.join(WORK, "flint_loaders"), path)
        row = {"file": name, "tensors": int(n), "flint_us": whole / 1e3}
        if path.endswith(".safetensors"):
            row["flint_parser_only_us"] = parse / 1e3
            rn, rust_ns = median_runs(rust, "open", path)
            assert rn == n, (name, rn, n)
            row["rust_crate_us"] = rust_ns / 1e3
            row["flint_python_us"] = time_python(lambda: loader.open_safetensors(vw_native, path).close())
            try:
                from safetensors import safe_open

                def official():
                    with safe_open(path, "np"):
                        pass

                row["python_package_us"] = time_python(official)
            except ImportError:
                pass
        else:
            row["flint_python_us"] = time_python(lambda: loader.open_gguf(vw_native, path).close())
            if "GGML_BASE" in os.environ:
                row["llama_cpp_us"] = time_python(llama_open(path))
            try:
                from gguf import GGUFReader

                row["python_package_us"] = time_python(lambda: GGUFReader(path))
            except ImportError:
                pass
        rows.append(row)
        print(json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()}), flush=True)


def remote_loaders(host, only):
    # Native programs only. The files are sent as a header and a size, and made again on the host.
    ssh = ["ssh", "-o", "BatchMode=yes", host]
    tmp = subprocess.run([*ssh, "mktemp -d"], capture_output=True, text=True, check=True).stdout.strip()
    try:
        flint_bin = os.path.join(WORK, "flint_loaders_x86")
        flint_build("bench_loaders.fl", flint_bin, "--target", "x86_64-linux", "--simd", "avx2")
        subprocess.run(["scp", "-q", "-r", flint_bin, os.path.join(HERE, "rust", "Cargo.toml"), os.path.join(HERE, "rust", "src"), f"{host}:{tmp}/"], check=True)
        subprocess.run([*ssh, f"cd {tmp} && chmod +x flint_loaders_x86 && cargo build --release --quiet --target-dir {tmp}/target"], check=True)
        for name, url in MODELS.items():
            if only not in name:
                continue
            path = model(name, url)
            with open(path, "rb") as f:
                head = f.read(8)
                head += f.read(16 * 2**20 - 8 if url.endswith(".gguf") else struct.unpack("<Q", head)[0])
            subprocess.run([*ssh, f"cat > {tmp}/m && truncate -s {os.path.getsize(path)} {tmp}/m"], input=head, check=True)
            loop = f"cd {tmp} && for i in $(seq {RUNS}); do "
            out = subprocess.run([*ssh, loop + "./flint_loaders_x86 m | xargs; done"], capture_output=True, text=True, check=True).stdout
            n, whole, parse = (statistics.median(c) for c in zip(*(map(int, l.split()) for l in out.splitlines())))
            row = {"file": name, "tensors": int(n), "flint_us": whole / 1e3}
            if not url.endswith(".gguf"):
                row["flint_parser_only_us"] = parse / 1e3
                out = subprocess.run([*ssh, loop + "target/release/verified-alternatives open m | xargs; done"], capture_output=True, text=True, check=True).stdout
                row["rust_crate_us"] = statistics.median(int(l.split()[1]) for l in out.splitlines()) / 1e3
            print(json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    finally:
        subprocess.run([*ssh, f"rm -rf {tmp}"], check=True)


def rust_build():
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=os.path.join(HERE, "rust"), check=True)
    return os.path.join(HERE, "rust", "target", "release", "verified-alternatives")


def print_simd(label, nums):
    for i, n in enumerate((31, 256, 4096, 65536)):
        row = {k: round(v / 1000, 2) for k, v in zip(("is_ascii", "find_byte", "find_any2", "count_byte", "utf8_ascii", "utf8_mixed"), nums[i * 7:])}
        print(json.dumps({"program": label, "bytes": n, "ns_per_call": row}), flush=True)


def simd(host):
    if not host:
        out = os.path.join(WORK, "flint_simd")
        flint_build("bench_simd.fl", out)
        print_simd("Flint NEON", median_runs(out))
        print_simd("Rust crates", median_runs(rust_build(), "simd"))
        print_simd("Rust, UTF-8 with std", median_runs(rust_build(), "simd", "std"))
        return
    ssh = ["ssh", "-o", "BatchMode=yes", host]
    tmp = subprocess.run([*ssh, "mktemp -d"], capture_output=True, text=True, check=True).stdout.strip()
    try:
        files = [os.path.join(HERE, "rust", "Cargo.toml"), os.path.join(HERE, "rust", "src")]
        for w in ("sse2", "avx2", "avx512"):
            files.append(os.path.join(WORK, f"flint_{w}"))
            flint_build("bench_simd.fl", files[-1], "--target", "x86_64-linux", "--simd", w)
        subprocess.run(["scp", "-q", "-r", *files, f"{host}:{tmp}/"], check=True)
        subprocess.run([*ssh, f"cd {tmp} && chmod +x flint_* && cargo build --release --quiet --target-dir {tmp}/target"], check=True)
        for label, prog in (("Flint SSE2", "flint_sse2"), ("Flint AVX2", "flint_avx2"), ("Flint AVX-512", "flint_avx512"), ("Rust crates", "target/release/verified-alternatives simd"), ("Rust, UTF-8 with std", "target/release/verified-alternatives simd std")):
            print_simd(label, median_runs(*ssh, f"cd {tmp} && ./{prog}"))
    finally:
        subprocess.run([*ssh, f"rm -rf {tmp}"], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["loaders", "simd"])
    ap.add_argument("--host")
    ap.add_argument("--only", default="", help="a part of a model name")
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    if a.what == "simd":
        simd(a.host)
    elif a.host:
        remote_loaders(a.host, a.only)
    else:
        loaders(a.only)
