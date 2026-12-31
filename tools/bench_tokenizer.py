#!/usr/bin/env python3
"""Tokenizer benchmark with the real `cl100k_base` vocabulary and real text.

`tools/bench_realworld.py` uses a synthetic vocabulary: about 2,000 tokens in use, and filler to
100,256. This script uses the published `cl100k_base` file, and three texts:

  - book: "War and Peace" from Project Gutenberg (English, 3.2 MiB).
  - code: the Rust source of the Flint compiler at `CODE_REV` (3.5 MiB).
  - long: 200 words of 1,000 letters. The merge step takes a time that increases with the square
    of the length of a word, so this is the worst type of input.

It compares:
  - Flint (`examples/bench_tokenizer.fl`).
  - The `tiktoken-rs` crate (`benchmarks/rust_crates`). Its tokens must equal the Flint tokens.
  - One Rust file with the same table design as Flint (`RUST_TOK_TUNED`). Its text splitter is
    simpler, so its tokens can differ. The script prints the token count.

"whole" is the time of the process. "encode" is the time of the encode call on one thread.
The programs run one at a time. Downloads and binaries go to `target/bench-tokenizer/`.

    cargo build --release
    python3 tools/bench_tokenizer.py [--runs N]
"""

import argparse
import hashlib
import os
import statistics
import struct
import subprocess
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(REPO, "target", "bench-tokenizer")
sys.path.insert(0, os.path.join(REPO, "tools"))
import bench_realworld  # noqa: E402

VOCAB_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
VOCAB_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
BOOK_URL = "https://www.gutenberg.org/files/2600/2600-0.txt"
CODE_REV = "4212b59723f0e73065882c07edd0b5cbebac96a0"


def download(url, name, sha256=None):
    path = os.path.join(WORK, name)
    if not os.path.exists(path):
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    data = open(path, "rb").read()
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{path}: the SHA-256 is not correct. Remove the file and try again.")
    return data


def code_corpus():
    def git(*args):
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, check=True).stdout

    names = git("ls-tree", "-r", "--name-only", CODE_REV, "crates").decode().split("\n")
    return b"".join(git("show", f"{CODE_REV}:{n}") for n in sorted(names) if n.endswith(".rs"))


def build():
    flint = os.path.join(REPO, "target", "release", "flint")
    flint_bin = os.path.join(WORK, "flint_tok")
    subprocess.run(
        [flint, "build", os.path.join(REPO, "examples", "bench_tokenizer.fl"), "-o", flint_bin],
        check=True, stdout=subprocess.DEVNULL,
    )
    rust_src, rust_bin = os.path.join(WORK, "one_file.rs"), os.path.join(WORK, "one_file")
    with open(rust_src, "w") as f:
        f.write(bench_realworld.RUST_TOK_TUNED)
    subprocess.run(
        ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", "-A", "warnings",
         rust_src, "-o", rust_bin],
        check=True,
    )
    crates = os.path.join(REPO, "benchmarks", "rust_crates")
    subprocess.run(["cargo", "build", "--release", "--quiet", "--bin", "bench_tiktoken_crate"], cwd=crates, check=True)
    crate_bin = os.path.join(crates, "target", "release", "bench_tiktoken_crate")
    return {"Flint": flint_bin, "tiktoken-rs": crate_bin, "one Rust file": rust_bin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    runs = ap.parse_args().runs

    os.makedirs(WORK, exist_ok=True)
    vocab = download(VOCAB_URL, "cl100k_base.tiktoken", VOCAB_SHA256)
    texts = {"book": download(BOOK_URL, "book.txt"), "code": code_corpus(), "long": (b"abcdefghij" * 100 + b" ") * 200}
    programs = build()

    for name, text in texts.items():
        bundle = os.path.join(WORK, f"{name}.bin")
        with open(bundle, "wb") as f:
            f.write(struct.pack("<Q", len(vocab)) + vocab + text)

        samples = {p: [] for p in programs}
        tokens = {}
        for i in range(runs + 2):  # The first 2 runs only fill the file cache.
            for p, path in programs.items():
                t0 = time.perf_counter()
                out = subprocess.run([path, bundle], capture_output=True, text=True, check=True).stdout.split()
                whole = (time.perf_counter() - t0) * 1e3
                tokens[p] = (int(out[0]), out[1])
                if i >= 2:
                    samples[p].append((whole, int(out[2]) / 1e6))

        if tokens["Flint"] != tokens["tiktoken-rs"]:
            raise SystemExit(f"{name}: Flint and tiktoken-rs do not give the same tokens: {tokens}")

        print(f"\n{name}: {len(text):,} bytes, median of {runs} runs")
        med = {p: tuple(statistics.median(c) for c in zip(*s)) for p, s in samples.items()}
        for p, (whole, encode) in med.items():
            rate = len(text) / 2**20 / (encode / 1e3)
            print(
                f"  {p:14} whole {whole:7.1f} ms ({whole / med['Flint'][0]:5.2f}x)   "
                f"encode {encode:7.1f} ms ({encode / med['Flint'][1]:5.2f}x)   "
                f"{rate:6.1f} MiB/s   {tokens[p][0]:,} tokens"
            )


if __name__ == "__main__":
    main()
