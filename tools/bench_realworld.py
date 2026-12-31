#!/usr/bin/env python3
"""
Whole-process, apples-to-apples real-world package benchmarks: Flint vs Rust (-O3 native).

Workloads:
  1. Bulk BPE Tokenization (`cl100k_base` `CoreBPE`, ~4 MiB English+code+JSON corpus,
     2,048-token trained `.tiktoken` vocab):
       - Flint (`examples/bench_tokenizer.fl`, native ARM64 via general SSA)
       - Rust official-style `CoreBPE` (`HashMap<Vec<u8>, u32>` SipHash + `_byte_pair_merge`)
       - Rust tuned `CoreBPE` (identical flat FNV-1a open-addressing table + reusable scratch)
     Asserts 100% identical `token_count` AND `fnv1a_over_u32_tokens` across all three.

  2. Constrained Grammar Mask Generation (`TokTrie` + JSON Schema DFA, 2,048-token vocab,
     200 full 55-step episodes = 11,200 full 2,049-token bitmask computations):
       - Flint (`examples/bench_grammar.fl`)
       - Rust (`TokTrie` + DFA mask computation, `-O3 -C target-cpu=native`)
     Asserts 100% identical `total_allowed` AND `fnv1a_mask_words_checksum` (all 22.9M bits).

  3. Bulk `.safetensors` Header Parse, Full Validation & Lookup (640-tensor 64-layer
     checkpoint, 200 full parses + overlap/shape validation + 100,000 O(1) lookups):
       - Flint (`examples/bench_safetensors.fl`)
       - Rust (`mmap` + zero-copy JSON header parse + overlap validation + `HashMap` lookup)
     Asserts 100% identical `checksum`.

Every build time is whole-process wall time (`flint build --no-cache` vs `rustc -O3`).
Every runtime is reported as BOTH whole-process wall time AND in-process kernel time.
"""
import base64
import json
import os
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLINT = os.path.join(REPO, "target/release/flint")


def time_cmd(cmd, runs=5, warmup=1):
    for _ in range(warmup):
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_ms = []
    last_out = ""
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter()
        last_out = r.stdout.strip()
        wall_ms.append((t1 - t0) * 1000.0)
    return statistics.median(wall_ms), min(wall_ms), last_out


def time_multi_out(cmd, n_ints, runs=5, warmup=1):
    for _ in range(warmup):
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_ms = []
    kern_ms = []
    vals = None
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter()
        lines = [int(x) for x in r.stdout.strip().splitlines()]
        assert len(lines) == n_ints, f"expected {n_ints} lines, got {lines}"
        cur_vals = tuple(lines[:-1])
        kns = lines[-1]
        if vals is None:
            vals = cur_vals
        else:
            assert cur_vals == vals, f"non-deterministic output: {cur_vals} != {vals}"
        wall_ms.append((t1 - t0) * 1000.0)
        kern_ms.append(kns / 1e6)
    return statistics.median(wall_ms), statistics.median(kern_ms), vals


def build_realistic_corpus_and_vocab(tmp):
    """Build a realistic ~4 MiB mixed English/code/JSON corpus and a 2,048-token BPE vocab."""
    seed_block = (
        "In systems programming, predictable latency matters as much as peak throughput. "
        "We're compiling direct ARM64 machine code without LLVM, and it's fast enough that "
        "you'll barely notice a cold rebuild. They've tested mmap, tokenizers, and FSM masks.\n"
        '{"model": "deepseek-v4", "ok": true, "count": 42, "tag": "fast", "score": 99, '
        '"tokens": [101, 202, 303, 404, 505], "usage": {"prompt_tokens": 1280, "completion_tokens": 512}}\n'
        "fn compute_attention(q: Slice<f32>, k: Slice<f32>, v: Slice<f32>, head_dim: usize) -> f32 {\n"
        "  let mut acc: f32 = 0.0;\n"
        "  for i in 0..head_dim {\n"
        "    acc = acc + q[i] * k[i];\n"
        "  }\n"
        "  acc\n"
        "}\n"
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\n"
        "data: {\"id\":\"chatcmpl-987654\",\"choices\":[{\"delta\":{\"content\":\"Hello world!\"}}]}\n\n"
        "Can't stop won't stop; I'm testing contractions: he's, she'd, we'll, they're, isn't, wouldn't.\n"
        "Numbers: 0, 1, 12, 123, 1234, 12345, 987654321, 3.1415926535, 0xdeadbeef, 2026-12-28T14:49:49Z.\n"
        "The quick brown fox jumps over the lazy dog while constrained decoding enforces valid JSON schemas.\n"
    )
    # Build varied ~32 KiB base block so BPE sees realistic token diversity
    chunks = []
    for k in range(36):
        chunks.append(
            f"// section {k}: layer_{k % 64}.self_attn.q_proj.weight offset={k * 4096}\n"
            + seed_block.replace("42", str(42 + k)).replace("fast", "fast" if k % 2 == 0 else "safe")
        )
    base_text = "".join(chunks)
    base_bytes = base_text.encode("utf-8")

    # Train 1,792 real BPE merges on word-like pieces of base_bytes -> 2,048-token vocab!
    # Keep pieces small & realistic (split on spaces/newlines, keeping leading space)
    words = []
    cur = bytearray()
    for b in base_bytes[:16384]:
        if b in (32, 10) and cur:
            words.append(tuple(cur))
            cur = bytearray([b])
        else:
            cur.append(b)
    if cur:
        words.append(tuple(cur))
    word_counts = Counter(words)

    vocab_tokens = [bytes([b]) for b in range(256)]
    seq_counts = dict(word_counts)
    next_id = 256
    target_vocab = 2048
    while next_id < target_vocab:
        pair_counts = Counter()
        for seq, cnt in seq_counts.items():
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += cnt
        if not pair_counts:
            break
        best_pair, best_cnt = pair_counts.most_common(1)[0]
        if best_cnt < 2:
            break
        merged_bytes = vocab_tokens[best_pair[0]] + vocab_tokens[best_pair[1]]
        vocab_tokens.append(merged_bytes)
        new_seq_counts = {}
        a, b = best_pair
        for seq, cnt in seq_counts.items():
            out = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    out.append(next_id)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            t = tuple(out)
            new_seq_counts[t] = new_seq_counts.get(t, 0) + cnt
        seq_counts = new_seq_counts
        next_id += 1

    # Add deterministic filler multi-byte tokens if needed to reach exact 2,048 entries
    seen = set(vocab_tokens)
    filler_idx = 0
    while len(vocab_tokens) < target_vocab:
        cand = f"tok_{filler_idx:04d}".encode("ascii")
        filler_idx += 1
        if cand not in seen:
            seen.add(cand)
            vocab_tokens.append(cand)

    vocab_lines = []
    for rank, tok in enumerate(vocab_tokens):
        b64 = base64.b64encode(tok).decode("ascii")
        vocab_lines.append(f"{b64} {rank}\n")
    vocab_bytes = "".join(vocab_lines).encode("ascii")

    # Build ~4 MiB corpus
    reps = max(1, (4 * 1024 * 1024) // len(base_bytes))
    corpus_bytes = base_bytes * reps

    vocab_path = os.path.join(tmp, "vocab_2048.tiktoken")
    with open(vocab_path, "wb") as f:
        f.write(vocab_bytes)

    bundle_path = os.path.join(tmp, "tok_bundle_4mb.bin")
    with open(bundle_path, "wb") as f:
        f.write(struct.pack("<Q", len(vocab_bytes)))
        f.write(vocab_bytes)
        f.write(corpus_bytes)

    # Also build a cl100k_base-scale 100,256-token vocab (~262k hash slots, L2/L3 cache pressure!)
    vocab_100k = list(vocab_tokens)
    extra_idx = 0
    while len(vocab_100k) < 100256:
        cand = f" w{extra_idx:06x}".encode("ascii")
        extra_idx += 1
        vocab_100k.append(cand)
    vocab_100k_bytes = "".join(
        f"{base64.b64encode(tok).decode('ascii')} {rank}\n" for rank, tok in enumerate(vocab_100k)
    ).encode("ascii")
    bundle_100k_path = os.path.join(tmp, "tok_bundle_100k_4mb.bin")
    with open(bundle_100k_path, "wb") as f:
        f.write(struct.pack("<Q", len(vocab_100k_bytes)))
        f.write(vocab_100k_bytes)
        f.write(corpus_bytes)

    return vocab_path, bundle_path, bundle_100k_path, len(vocab_tokens), len(vocab_100k), len(corpus_bytes)


def build_realistic_safetensors(tmp):
    """Build a realistic 640-tensor (64-layer) `.safetensors` file (~10 MiB total)."""
    header = {"__metadata__": {"format": "pt", "architecture": "deepseek_v4", "layers": "64"}}
    offset = 0
    layer_specs = [
        ("self_attn.q_proj.weight", "BF16", [64, 64]),
        ("self_attn.k_proj.weight", "BF16", [64, 16]),
        ("self_attn.v_proj.weight", "BF16", [64, 16]),
        ("self_attn.o_proj.weight", "BF16", [64, 64]),
        ("mlp.gate_proj.weight", "F8_E4M3", [128, 64]),
        ("mlp.up_proj.weight", "F8_E4M3", [128, 64]),
        ("mlp.down_proj.weight", "F8_E4M3", [64, 128]),
        ("input_layernorm.weight", "F32", [64]),
        ("post_attention_layernorm.weight", "F32", [64]),
        ("rotary_emb.inv_freq", "F32", [32]),
    ]
    dtype_sizes = {"BF16": 2, "F8_E4M3": 1, "F32": 4}
    for layer in range(64):
        for suffix, dt, shape in layer_specs:
            n_elems = 1
            for d in shape:
                n_elems *= d
            n_bytes = n_elems * dtype_sizes[dt]
            name = f"model.layers.{layer}.{suffix}"
            header[name] = {
                "dtype": dt,
                "shape": shape,
                "data_offsets": [offset, offset + n_bytes],
            }
            offset += n_bytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    st_path = os.path.join(tmp, "model_640.safetensors")
    with open(st_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        # Write zeroed tensor payload (exact required length for bounds validation)
        f.truncate(8 + len(hdr_bytes) + offset)
    return st_path, len(header) - 1, len(hdr_bytes), 8 + len(hdr_bytes) + offset


RUST_MMAP_PRELUDE = r'''
use std::ffi::CString;
use std::os::raw::{c_int, c_void};
use std::time::Instant;

unsafe extern "C" {
    fn open(path: *const i8, oflag: c_int, ...) -> c_int;
    fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
    fn close(fd: c_int) -> c_int;
}

fn mmap_file(path: &str) -> &'static [u8] {
    let cpath = CString::new(path).unwrap();
    unsafe {
        let fd = open(cpath.as_ptr(), 0);
        assert!(fd >= 0, "open failed");
        let len = lseek(fd, 0, 2) as usize;
        let ptr = mmap(std::ptr::null_mut(), len, 1, 2, fd, 0);
        close(fd);
        assert!(ptr != (-1isize) as *mut c_void, "mmap failed");
        std::slice::from_raw_parts(ptr as *const u8, len)
    }
}
'''

RUST_CL100K_PRETOK = r'''
#[inline(always)]
fn b64_val(b: u8) -> u8 {
    match b {
        b'A'..=b'Z' => b - b'A',
        b'a'..=b'z' => b - b'a' + 26,
        b'0'..=b'9' => b - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => 255,
    }
}

fn base64_decode(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((s.len() * 3) / 4);
    let mut i = 0;
    while i + 3 < s.len() {
        let a = b64_val(s[i]);
        let b = b64_val(s[i + 1]);
        let c = if s[i + 2] == b'=' { 0 } else { b64_val(s[i + 2]) };
        let d = if s[i + 3] == b'=' { 0 } else { b64_val(s[i + 3]) };
        out.push((a << 2) | (b >> 4));
        if s[i + 2] != b'=' {
            out.push((b << 4) | (c >> 2));
        }
        if s[i + 3] != b'=' {
            out.push((c << 6) | d);
        }
        i += 4;
    }
    out
}

#[inline(always)]
fn is_ascii_letter(b: u8) -> bool {
    b.is_ascii_alphabetic()
}

#[inline(always)]
fn is_ascii_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

#[inline(always)]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline(always)]
fn is_punct_or_sym(b: u8) -> bool {
    !is_ascii_ws(b) && !is_ascii_letter(b) && !is_ascii_digit(b)
}

#[inline(always)]
fn cl100k_contraction(xs: &[u8], pos: usize) -> usize {
    if pos < xs.len() && xs[pos] == b'\'' {
        if pos + 2 <= xs.len() {
            let c1 = xs[pos + 1].to_ascii_lowercase();
            if matches!(c1, b's' | b't' | b'm' | b'd') {
                return pos + 2;
            }
            if pos + 3 <= xs.len() {
                let c2 = xs[pos + 2].to_ascii_lowercase();
                if (c1 == b'r' && c2 == b'e') || (c1 == b'v' && c2 == b'e') || (c1 == b'l' && c2 == b'l') {
                    return pos + 3;
                }
            }
        }
    }
    pos
}

#[inline]
fn pretokenize_cl100k_next(xs: &[u8], pos: usize) -> usize {
    let n = xs.len();
    if pos >= n {
        return pos;
    }
    let b0 = xs[pos];

    // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if b0 == b'\'' {
        let ce = cl100k_contraction(xs, pos);
        if ce > pos {
            return ce;
        }
    }

    // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
    if is_ascii_letter(b0) {
        let mut p = pos + 1;
        while p < n && is_ascii_letter(xs[p]) {
            p += 1;
        }
        return p;
    }
    if b0 != b'\r' && b0 != b'\n' && !is_ascii_digit(b0) {
        if pos + 1 < n && is_ascii_letter(xs[pos + 1]) {
            let mut p = pos + 2;
            while p < n && is_ascii_letter(xs[p]) {
                p += 1;
            }
            return p;
        }
    }

    // Branch 3: \p{N}{1,3}
    if is_ascii_digit(b0) {
        let mut p = pos + 1;
        let mut cnt = 1;
        while cnt < 3 && p < n && is_ascii_digit(xs[p]) {
            p += 1;
            cnt += 1;
        }
        return p;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
    if b0 == b' ' && pos + 1 < n && is_punct_or_sym(xs[pos + 1]) {
        let mut p = pos + 2;
        while p < n && is_punct_or_sym(xs[p]) {
            p += 1;
        }
        while p < n && (xs[p] == b'\r' || xs[p] == b'\n') {
            p += 1;
        }
        return p;
    }
    if is_punct_or_sym(b0) {
        let mut p = pos + 1;
        while p < n && is_punct_or_sym(xs[p]) {
            p += 1;
        }
        while p < n && (xs[p] == b'\r' || xs[p] == b'\n') {
            p += 1;
        }
        return p;
    }

    // Branch 5/6/7: \s*[\r\n]+ | \s+(?!\S) | \s+
    if is_ascii_ws(b0) {
        let mut p = pos;
        let mut last_nl_end = pos;
        let mut prev_ws_start = pos;
        while p < n && is_ascii_ws(xs[p]) {
            prev_ws_start = p;
            p += 1;
            if xs[p - 1] == b'\n' || xs[p - 1] == b'\r' {
                last_nl_end = p;
            }
        }
        if last_nl_end > pos {
            return last_nl_end;
        }
        if p == n {
            return p;
        }
        if prev_ws_start > pos {
            return prev_ws_start;
        }
        return p;
    }

    pos + 1
}
'''

RUST_TOK_OFFICIAL = RUST_MMAP_PRELUDE + RUST_CL100K_PRETOK + r'''
use std::collections::HashMap;

type Rank = u32;

// Verbatim official tiktoken `_byte_pair_merge` from `tiktoken/src/lib.rs`
fn byte_pair_merge(ranks: &HashMap<Vec<u8>, Rank>, piece: &[u8]) -> Vec<(usize, Rank)> {
    let mut parts = Vec::with_capacity(piece.len() + 1);
    let mut min_rank: (Rank, usize) = (Rank::MAX, usize::MAX);
    for i in 0..piece.len() - 1 {
        let rank = *ranks.get(&piece[i..i + 2]).unwrap_or(&Rank::MAX);
        if rank < min_rank.0 {
            min_rank = (rank, i);
        }
        parts.push((i, rank));
    }
    parts.push((piece.len() - 1, Rank::MAX));
    parts.push((piece.len(), Rank::MAX));

    let get_rank = |parts: &Vec<(usize, Rank)>, i: usize| {
        if (i + 3) < parts.len() {
            *ranks.get(&piece[parts[i].0..parts[i + 3].0]).unwrap_or(&Rank::MAX)
        } else {
            Rank::MAX
        }
    };

    while min_rank.0 != Rank::MAX {
        let i = min_rank.1;
        if i > 0 {
            parts[i - 1].1 = get_rank(&parts, i - 1);
        }
        parts[i].1 = get_rank(&parts, i);
        parts.remove(i + 1);

        min_rank = (Rank::MAX, usize::MAX);
        for (i, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
            if rank < min_rank.0 {
                min_rank = (rank, i);
            }
        }
    }
    parts
}

fn encode_ordinary(ranks: &HashMap<Vec<u8>, Rank>, text: &[u8]) -> Vec<Rank> {
    let mut ret = Vec::with_capacity(text.len() / 3 + 16);
    let mut pos = 0;
    while pos < text.len() {
        let end = pretokenize_cl100k_next(text, pos);
        let piece = &text[pos..end];
        if let Some(&token) = ranks.get(piece) {
            ret.push(token);
        } else {
            for part in byte_pair_merge(ranks, piece).windows(2) {
                ret.push(ranks[&piece[part[0].0..part[1].0]]);
            }
        }
        pos = end;
    }
    ret
}

fn load_vocab(data: &[u8]) -> HashMap<Vec<u8>, Rank> {
    let mut map = HashMap::with_capacity(4096);
    for line in data.split(|&b| b == b'\n') {
        if line.is_empty() { continue; }
        if let Some(sp) = line.iter().position(|&b| b == b' ') {
            let tok = base64_decode(&line[..sp]);
            let mut rank: u32 = 0;
            for &d in &line[sp + 1..] {
                if d.is_ascii_digit() {
                    rank = rank * 10 + (d - b'0') as u32;
                }
            }
            map.insert(tok, rank);
        }
    }
    map
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let data = mmap_file(&path);
    let vocab_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    let vocab_slice = &data[8..8 + vocab_len];
    let corpus = &data[8 + vocab_len..];
    let ranks = load_vocab(vocab_slice);

    let warm_end = corpus.len().min(4096);
    let _ = encode_ordinary(&ranks, &corpus[..warm_end]);

    let t0 = Instant::now();
    let ids = encode_ordinary(&ranks, corpus);
    let dt = t0.elapsed().as_nanos() as u64;

    let mut h: u64 = 0xcbf29ce484222325;
    for &tid in &ids {
        h = (h ^ (tid as u64)).wrapping_mul(0x100000001b3);
    }
    println!("{}", ids.len());
    println!("{}", h);
    println!("{}", dt);
}
'''

RUST_TOK_TUNED = RUST_MMAP_PRELUDE + RUST_CL100K_PRETOK + r'''
// Tuned Rust CoreBPE using the exact same flat FNV-1a open-addressing table,
// O(1) single-byte table, and reusable scratch buffer as Flint's `packages/tokenizer/bpe.fl`.
const NONE: u32 = u32::MAX;

#[inline(always)]
fn fnv1a(xs: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in xs {
        h = (h ^ (b as u64)).wrapping_mul(0x100000001b3);
    }
    h
}

struct FastBpe {
    byte_rank: [u32; 256],
    key_buf: Vec<u8>,
    ht_hash: Vec<u64>,
    ht_off: Vec<u32>,
    ht_len: Vec<u32>,
    ht_rank: Vec<u32>,
    ht_mask: usize,
}

impl FastBpe {
    fn from_tiktoken(data: &[u8]) -> Self {
        let mut entries: Vec<(Vec<u8>, u32)> = Vec::with_capacity(4096);
        for line in data.split(|&b| b == b'\n') {
            if line.is_empty() { continue; }
            if let Some(sp) = line.iter().position(|&b| b == b' ') {
                let tok = base64_decode(&line[..sp]);
                let mut rank: u32 = 0;
                for &d in &line[sp + 1..] {
                    if d.is_ascii_digit() {
                        rank = rank * 10 + (d - b'0') as u32;
                    }
                }
                entries.push((tok, rank));
            }
        }
        let mut cap = 64usize;
        while cap < entries.len() * 4 {
            cap *= 2;
        }
        let mut byte_rank = [NONE; 256];
        let mut key_buf = Vec::with_capacity(entries.len() * 8);
        let mut ht_hash = vec![0u64; cap];
        let mut ht_off = vec![0u32; cap];
        let mut ht_len = vec![0u32; cap];
        let mut ht_rank = vec![NONE; cap];
        let ht_mask = cap - 1;
        for (tok, rank) in entries {
            if tok.len() == 1 {
                byte_rank[tok[0] as usize] = rank;
            }
            let h = fnv1a(&tok);
            let off = key_buf.len() as u32;
            let len = tok.len() as u32;
            key_buf.extend_from_slice(&tok);
            let mut slot = (h as usize) & ht_mask;
            while ht_rank[slot] != NONE {
                slot = (slot + 1) & ht_mask;
            }
            ht_hash[slot] = h;
            ht_off[slot] = off;
            ht_len[slot] = len;
            ht_rank[slot] = rank;
        }
        Self { byte_rank, key_buf, ht_hash, ht_off, ht_len, ht_rank, ht_mask }
    }

    #[inline(always)]
    fn lookup(&self, key: &[u8]) -> u32 {
        if key.len() == 1 {
            return self.byte_rank[key[0] as usize];
        }
        let h = fnv1a(key);
        let mut slot = (h as usize) & self.ht_mask;
        loop {
            let r = self.ht_rank[slot];
            if r == NONE {
                return NONE;
            }
            if self.ht_hash[slot] == h && (self.ht_len[slot] as usize) == key.len() {
                let off = self.ht_off[slot] as usize;
                if &self.key_buf[off..off + key.len()] == key {
                    return r;
                }
            }
            slot = (slot + 1) & self.ht_mask;
        }
    }

    fn encode_ordinary(&self, text: &[u8]) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        let mut p_start: Vec<u32> = Vec::with_capacity(64);
        let mut p_rank: Vec<u32> = Vec::with_capacity(64);
        let mut pos = 0;
        while pos < text.len() {
            let end = pretokenize_cl100k_next(text, pos);
            let piece = &text[pos..end];
            let whole = self.lookup(piece);
            if whole != NONE {
                out.push(whole);
            } else {
                p_start.clear();
                p_rank.clear();
                let mut min_rank = NONE;
                let mut min_idx = 0usize;
                for i in 0..piece.len() - 1 {
                    let r = self.lookup(&piece[i..i + 2]);
                    if r < min_rank {
                        min_rank = r;
                        min_idx = i;
                    }
                    p_start.push(i as u32);
                    p_rank.push(r);
                }
                p_start.push((piece.len() - 1) as u32);
                p_rank.push(NONE);
                p_start.push(piece.len() as u32);
                p_rank.push(NONE);

                while min_rank != NONE {
                    let i = min_idx;
                    let len = p_start.len();
                    if i > 0 {
                        p_rank[i - 1] = if i + 2 < len {
                            self.lookup(&piece[p_start[i - 1] as usize..p_start[i + 2] as usize])
                        } else {
                            NONE
                        };
                    }
                    p_rank[i] = if i + 3 < len {
                        self.lookup(&piece[p_start[i] as usize..p_start[i + 3] as usize])
                    } else {
                        NONE
                    };
                    p_start.remove(i + 1);
                    p_rank.remove(i + 1);

                    min_rank = NONE;
                    min_idx = 0;
                    for j in 0..p_rank.len() - 1 {
                        let r = p_rank[j];
                        if r < min_rank {
                            min_rank = r;
                            min_idx = j;
                        }
                    }
                }
                for j in 0..p_start.len() - 1 {
                    let s = p_start[j] as usize;
                    let e = p_start[j + 1] as usize;
                    out.push(self.lookup(&piece[s..e]));
                }
            }
            pos = end;
        }
        out
    }
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let data = mmap_file(&path);
    let vocab_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    let vocab_slice = &data[8..8 + vocab_len];
    let corpus = &data[8 + vocab_len..];
    let bpe = FastBpe::from_tiktoken(vocab_slice);

    let warm_end = corpus.len().min(4096);
    let _ = bpe.encode_ordinary(&corpus[..warm_end]);

    let t0 = Instant::now();
    let ids = bpe.encode_ordinary(corpus);
    let dt = t0.elapsed().as_nanos() as u64;

    let mut h: u64 = 0xcbf29ce484222325;
    for &tid in &ids {
        h = (h ^ (tid as u64)).wrapping_mul(0x100000001b3);
    }
    println!("{}", ids.len());
    println!("{}", h);
    println!("{}", dt);
}
'''

RUST_GRAMMAR_BENCH = RUST_MMAP_PRELUDE + r'''
#[inline(always)]
fn b64_val(b: u8) -> u8 {
    match b {
        b'A'..=b'Z' => b - b'A',
        b'a'..=b'z' => b - b'a' + 26,
        b'0'..=b'9' => b - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => 255,
    }
}

fn base64_decode(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((s.len() * 3) / 4);
    let mut i = 0;
    while i + 3 < s.len() {
        let a = b64_val(s[i]);
        let b = b64_val(s[i + 1]);
        let c = if s[i + 2] == b'=' { 0 } else { b64_val(s[i + 2]) };
        let d = if s[i + 3] == b'=' { 0 } else { b64_val(s[i + 3]) };
        out.push((a << 2) | (b >> 4));
        if s[i + 2] != b'=' { out.push((b << 4) | (c >> 2)); }
        if s[i + 3] != b'=' { out.push((c << 6) | d); }
        i += 4;
    }
    out
}

const NONE: u32 = u32::MAX;

struct TokTrie {
    eos_id: u32,
    vocab_size: u32,
    node_tok: Vec<u32>,
    node_head: Vec<u32>,
    edge_bc: Vec<u64>,
    edge_next: Vec<u32>,
    tok_bytes: Vec<Vec<u8>>,
}

impl TokTrie {
    fn new(eos_id: u32) -> Self {
        let vs = (eos_id + 1) as usize;
        Self {
            eos_id,
            vocab_size: eos_id + 1,
            node_tok: vec![NONE],
            node_head: vec![NONE],
            edge_bc: Vec::with_capacity(4096),
            edge_next: Vec::with_capacity(4096),
            tok_bytes: vec![Vec::new(); vs],
        }
    }

    fn add_token(&mut self, tok_id: u32, bytes: &[u8]) {
        if (tok_id as usize) < self.tok_bytes.len() {
            self.tok_bytes[tok_id as usize] = bytes.to_vec();
        }
        let mut cur = 0u32;
        for &b in bytes {
            let mut e = self.node_head[cur as usize];
            let mut found = NONE;
            while e != NONE {
                let bc = self.edge_bc[e as usize];
                if (bc & 0xFF) as u8 == b {
                    found = (bc >> 8) as u32;
                    break;
                }
                e = self.edge_next[e as usize];
            }
            if found == NONE {
                let child = self.node_tok.len() as u32;
                self.node_tok.push(NONE);
                self.node_head.push(NONE);
                let edge_idx = self.edge_bc.len() as u32;
                self.edge_bc.push(((child as u64) << 8) | (b as u64));
                self.edge_next.push(self.node_head[cur as usize]);
                self.node_head[cur as usize] = edge_idx;
                cur = child;
            } else {
                cur = found;
            }
        }
        self.node_tok[cur as usize] = tok_id;
    }

    fn mask_words(&self) -> usize {
        ((self.vocab_size as usize) + 63) / 64
    }
}

// Byte-level DFA matching exact schema:
// `{"ok": (true|false), "count": -?(0|[1-9][0-9]*), "tag": ("fast"|"safe"), "score": -?(0|[1-9][0-9]*)}`
struct Dfa {
    start: u32,
    cur: u32,
    accept: Vec<bool>,
    trans: Vec<Vec<(u8, u8, u32)>>,
}

impl Dfa {
    fn new() -> Self {
        Self { start: 0, cur: 0, accept: vec![false], trans: vec![Vec::new()] }
    }
    fn add_state(&mut self, acc: bool) -> u32 {
        let id = self.accept.len() as u32;
        self.accept.push(acc);
        self.trans.push(Vec::new());
        id
    }
    fn add_range(&mut self, from: u32, lo: u8, hi: u8, to: u32) {
        self.trans[from as usize].push((lo, hi, to));
    }
    fn add_lit(&mut self, mut st: u32, s: &[u8]) -> u32 {
        for &b in s {
            let nxt = self.add_state(false);
            self.add_range(st, b, b, nxt);
            st = nxt;
        }
        st
    }
    fn add_int(&mut self, st: u32, after: u32) {
        // -?(0|[1-9][0-9]*)
        let after_minus = self.add_state(false);
        self.add_range(st, b'-', b'-', after_minus);
        // zero
        self.add_range(st, b'0', b'0', after);
        self.add_range(after_minus, b'0', b'0', after);
        // [1-9][0-9]*
        let nz = self.add_state(false);
        self.add_range(st, b'1', b'9', nz);
        self.add_range(after_minus, b'1', b'9', nz);
        self.add_range(nz, b'0', b'9', nz);
        // Wait: `nz` can ALSO exit on whatever follows `after`! So we return both `after` and `nz`
        // Let's handle it cleanly by returning (after_zero, after_nz) below.
        let _ = after;
    }
    fn build_bench_schema() -> Self {
        let mut d = Self::new();
        let s0 = d.add_lit(0, b"{\"ok\": ");
        // true | false -> s_after_ok
        let s_after_ok = d.add_state(false);
        let t1 = d.add_lit(s0, b"tru");
        d.add_range(t1, b'e', b'e', s_after_ok);
        let f1 = d.add_lit(s0, b"fals");
        d.add_range(f1, b'e', b'e', s_after_ok);

        let s_cnt = d.add_lit(s_after_ok, b", \"count\": ");
        let s_cnt_neg = d.add_state(false);
        let s_cnt_z = d.add_state(false);
        let s_cnt_nz = d.add_state(false);
        d.add_range(s_cnt, b'-', b'-', s_cnt_neg);
        d.add_range(s_cnt, b'0', b'0', s_cnt_z);
        d.add_range(s_cnt_neg, b'0', b'0', s_cnt_z);
        d.add_range(s_cnt, b'1', b'9', s_cnt_nz);
        d.add_range(s_cnt_neg, b'1', b'9', s_cnt_nz);
        d.add_range(s_cnt_nz, b'0', b'9', s_cnt_nz);

        // `, "tag": "` follows both s_cnt_z and s_cnt_nz
        let s_after_comma1 = d.add_state(false);
        d.add_range(s_cnt_z, b',', b',', s_after_comma1);
        d.add_range(s_cnt_nz, b',', b',', s_after_comma1);
        let s_tag = d.add_lit(s_after_comma1, b" \"tag\": \"");
        let s_after_tag = d.add_state(false);
        let fa = d.add_lit(s_tag, b"fast");
        d.add_range(fa, b'"', b'"', s_after_tag);
        let sa = d.add_lit(s_tag, b"safe");
        d.add_range(sa, b'"', b'"', s_after_tag);

        let s_sc = d.add_lit(s_after_tag, b", \"score\": ");
        let s_sc_neg = d.add_state(false);
        let s_sc_z = d.add_state(false);
        let s_sc_nz = d.add_state(false);
        d.add_range(s_sc, b'-', b'-', s_sc_neg);
        d.add_range(s_sc, b'0', b'0', s_sc_z);
        d.add_range(s_sc_neg, b'0', b'0', s_sc_z);
        d.add_range(s_sc, b'1', b'9', s_sc_nz);
        d.add_range(s_sc_neg, b'1', b'9', s_sc_nz);
        d.add_range(s_sc_nz, b'0', b'9', s_sc_nz);

        let s_end = d.add_state(true);
        d.add_range(s_sc_z, b'}', b'}', s_end);
        d.add_range(s_sc_nz, b'}', b'}', s_end);
        d
    }

    #[inline(always)]
    fn next(&self, st: u32, b: u8) -> u32 {
        for &(lo, hi, to) in &self.trans[st as usize] {
            if b >= lo && b <= hi {
                return to;
            }
        }
        NONE
    }

    fn reset(&mut self) {
        self.cur = self.start;
    }

    fn advance_token(&mut self, tr: &TokTrie, tid: u32) -> bool {
        if tid == tr.eos_id {
            return self.accept[self.cur as usize];
        }
        let bs = &tr.tok_bytes[tid as usize];
        let mut st = self.cur;
        for &b in bs {
            st = self.next(st, b);
            if st == NONE { return false; }
        }
        self.cur = st;
        true
    }

    fn compute_mask(&self, tr: &TokTrie, mask: &mut [u64]) -> u64 {
        mask.fill(0);
        if self.cur == NONE { return 0; }
        let mut allowed = 0u64;
        if self.accept[self.cur as usize] {
            let tid = tr.eos_id as usize;
            mask[tid >> 6] |= 1u64 << (tid & 63);
            allowed += 1;
        }
        let mut work: Vec<u64> = Vec::with_capacity(64);
        work.push(self.cur as u64);
        while let Some(item) = work.pop() {
            let node = (item >> 32) as usize;
            let st = (item & 0xFFFFFFFF) as u32;
            let mut e = tr.node_head[node];
            while e != NONE {
                let bc = tr.edge_bc[e as usize];
                let ch = (bc & 0xFF) as u8;
                let child = (bc >> 8) as u32;
                let next_st = self.next(st, ch);
                if next_st != NONE {
                    let tok = tr.node_tok[child as usize];
                    if tok != NONE {
                        let w = (tok as usize) >> 6;
                        let bit = 1u64 << ((tok as usize) & 63);
                        if (mask[w] & bit) == 0 {
                            mask[w] |= bit;
                            allowed += 1;
                        }
                    }
                    work.push(((child as u64) << 32) | (next_st as u64));
                }
                e = tr.edge_next[e as usize];
            }
        }
        allowed
    }
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let vocab_data = mmap_file(&path);
    let mut tr = TokTrie::new(2048);
    for line in vocab_data.split(|&b| b == b'\n') {
        if line.is_empty() { continue; }
        if let Some(sp) = line.iter().position(|&b| b == b' ') {
            let tok = base64_decode(&line[..sp]);
            let mut rank: u32 = 0;
            for &d in &line[sp + 1..] {
                if d.is_ascii_digit() { rank = rank * 10 + (d - b'0') as u32; }
            }
            if !tok.is_empty() { tr.add_token(rank, &tok); }
        }
    }

    let mut dfa = Dfa::build_bench_schema();
    let mut mask = vec![0u64; tr.mask_words()];
    let sample = b"{\"ok\": true, \"count\": 42, \"tag\": \"fast\", \"score\": 99}";

    for _ in 0..10 {
        dfa.reset();
        for &b in sample {
            let _ = dfa.compute_mask(&tr, &mut mask);
            let _ = dfa.advance_token(&tr, b as u32);
        }
        let _ = dfa.compute_mask(&tr, &mut mask);
    }

    let t0 = Instant::now();
    let mut total_allowed: u64 = 0;
    let mut h: u64 = 0xcbf29ce484222325;
    for _ in 0..200 {
        dfa.reset();
        for &b in sample {
            let pop = dfa.compute_mask(&tr, &mut mask);
            total_allowed += pop;
            for &w in &mask {
                h = (h ^ w).wrapping_mul(0x100000001b3);
            }
            let _ = dfa.advance_token(&tr, b as u32);
        }
        let pop_end = dfa.compute_mask(&tr, &mut mask);
        total_allowed += pop_end;
        for &w in &mask {
            h = (h ^ w).wrapping_mul(0x100000001b3);
        }
    }
    let dt = t0.elapsed().as_nanos() as u64;

    println!("{}", total_allowed);
    println!("{}", h);
    println!("{}", dt);
}
'''

RUST_SAFETENSORS_BENCH = RUST_MMAP_PRELUDE + r'''
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct TensorInfo {
    dtype: u64,
    ndim: u64,
    dim0: u64,
    data_start: u64,
    data_end: u64,
}

fn dtype_from_bytes(s: &[u8]) -> (u64, u64) {
    match s {
        b"BOOL" => (1, 1),
        b"U8" => (2, 1),
        b"I8" => (3, 1),
        b"F8_E5M2" => (4, 1),
        b"F8_E4M3" => (5, 1),
        b"I16" => (6, 2),
        b"U16" => (7, 2),
        b"F16" => (8, 2),
        b"BF16" => (9, 2),
        b"I32" => (10, 4),
        b"U32" => (11, 4),
        b"F32" => (12, 4),
        b"I64" => (13, 8),
        b"U64" => (14, 8),
        b"F64" => (15, 8),
        b"F8_E8M0" => (16, 1),
        _ => (0, 0),
    }
}

#[inline(always)]
fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

fn parse_str<'a>(b: &'a [u8], i: usize) -> Option<(&'a [u8], usize)> {
    if i >= b.len() || b[i] != b'"' { return None; }
    let start = i + 1;
    let mut p = start;
    while p < b.len() {
        if b[p] == b'\\' { p += 2; continue; }
        if b[p] == b'"' { return Some((&b[start..p], p + 1)); }
        p += 1;
    }
    None
}

fn parse_u64(b: &[u8], mut i: usize) -> Option<(u64, usize)> {
    let start = i;
    let mut v: u64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v.checked_mul(10)?.checked_add((b[i] - b'0') as u64)?;
        i += 1;
    }
    if i == start { None } else { Some((v, i)) }
}

fn skip_json_val(b: &[u8], mut i: usize) -> Option<usize> {
    i = skip_ws(b, i);
    if i >= b.len() { return None; }
    match b[i] {
        b'"' => parse_str(b, i).map(|(_, n)| n),
        b'{' => {
            i = skip_ws(b, i + 1);
            if i < b.len() && b[i] == b'}' { return Some(i + 1); }
            loop {
                let (_, n) = parse_str(b, i)?;
                i = skip_ws(b, n);
                if i >= b.len() || b[i] != b':' { return None; }
                i = skip_json_val(b, i + 1)?;
                i = skip_ws(b, i);
                if i >= b.len() { return None; }
                if b[i] == b'}' { return Some(i + 1); }
                if b[i] != b',' { return None; }
                i = skip_ws(b, i + 1);
            }
        }
        b'[' => {
            i = skip_ws(b, i + 1);
            if i < b.len() && b[i] == b']' { return Some(i + 1); }
            loop {
                i = skip_json_val(b, i)?;
                i = skip_ws(b, i);
                if i >= b.len() { return None; }
                if b[i] == b']' { return Some(i + 1); }
                if b[i] != b',' { return None; }
                i = skip_ws(b, i + 1);
            }
        }
        _ => {
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r') {
                i += 1;
            }
            Some(i)
        }
    }
}

struct SafeTensors<'a> {
    valid: bool,
    map: HashMap<&'a [u8], TensorInfo>,
}

fn st_parse<'a>(data: &'a [u8]) -> SafeTensors<'a> {
    if data.len() < 8 {
        return SafeTensors { valid: false, map: HashMap::new() };
    }
    let hdr_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    if 8 + hdr_len > data.len() {
        return SafeTensors { valid: false, map: HashMap::new() };
    }
    let hdr = &data[8..8 + hdr_len];
    let payload_len = (data.len() - 8 - hdr_len) as u64;

    let mut i = skip_ws(hdr, 0);
    if i >= hdr.len() || hdr[i] != b'{' {
        return SafeTensors { valid: false, map: HashMap::new() };
    }
    i = skip_ws(hdr, i + 1);

    let est = (hdr_len / 96).max(16);
    let mut map: HashMap<&'a [u8], TensorInfo> = HashMap::with_capacity(est);
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(est);

    if i < hdr.len() && hdr[i] != b'}' {
        loop {
            let (name, n) = match parse_str(hdr, i) { Some(x) => x, None => return SafeTensors { valid: false, map } };
            i = skip_ws(hdr, n);
            if i >= hdr.len() || hdr[i] != b':' { return SafeTensors { valid: false, map }; }
            i = skip_ws(hdr, i + 1);

            if name == b"__metadata__" {
                i = match skip_json_val(hdr, i) { Some(x) => x, None => return SafeTensors { valid: false, map } };
            } else {
                if i >= hdr.len() || hdr[i] != b'{' { return SafeTensors { valid: false, map }; }
                i = skip_ws(hdr, i + 1);
                let mut dtype = 0u64;
                let mut elem_sz = 0u64;
                let mut ndim = 0u64;
                let mut dim0 = 0u64;
                let mut n_elems = 1u64;
                let mut data_start = 0u64;
                let mut data_end = 0u64;
                let mut has_off = false;

                while i < hdr.len() && hdr[i] != b'}' {
                    let (field, fnxt) = match parse_str(hdr, i) { Some(x) => x, None => return SafeTensors { valid: false, map } };
                    i = skip_ws(hdr, fnxt);
                    if i >= hdr.len() || hdr[i] != b':' { return SafeTensors { valid: false, map }; }
                    i = skip_ws(hdr, i + 1);
                    if field == b"dtype" {
                        let (dt_s, dn) = match parse_str(hdr, i) { Some(x) => x, None => return SafeTensors { valid: false, map } };
                        let (dt, sz) = dtype_from_bytes(dt_s);
                        dtype = dt;
                        elem_sz = sz;
                        i = dn;
                    } else if field == b"shape" {
                        if i >= hdr.len() || hdr[i] != b'[' { return SafeTensors { valid: false, map }; }
                        i = skip_ws(hdr, i + 1);
                        while i < hdr.len() && hdr[i] != b']' {
                            let (d, dn) = match parse_u64(hdr, i) { Some(x) => x, None => return SafeTensors { valid: false, map } };
                            if ndim == 0 { dim0 = d; }
                            ndim += 1;
                            n_elems = n_elems.saturating_mul(d);
                            i = skip_ws(hdr, dn);
                            if i < hdr.len() && hdr[i] == b',' { i = skip_ws(hdr, i + 1); }
                        }
                        if i >= hdr.len() { return SafeTensors { valid: false, map }; }
                        i += 1;
                    } else if field == b"data_offsets" {
                        if i >= hdr.len() || hdr[i] != b'[' { return SafeTensors { valid: false, map }; }
                        i = skip_ws(hdr, i + 1);
                        let (s, sn) = match parse_u64(hdr, i) { Some(x) => x, None => return SafeTensors { valid: false, map } };
                        i = skip_ws(hdr, sn);
                        if i >= hdr.len() || hdr[i] != b',' { return SafeTensors { valid: false, map }; }
                        i = skip_ws(hdr, i + 1);
                        let (e, en) = match parse_u64(hdr, i) { Some(x) => x, None => return SafeTensors { valid: false, map } };
                        i = skip_ws(hdr, en);
                        if i >= hdr.len() || hdr[i] != b']' { return SafeTensors { valid: false, map }; }
                        i += 1;
                        data_start = s;
                        data_end = e;
                        has_off = true;
                    } else {
                        i = match skip_json_val(hdr, i) { Some(x) => x, None => return SafeTensors { valid: false, map } };
                    }
                    i = skip_ws(hdr, i);
                    if i < hdr.len() && hdr[i] == b',' { i = skip_ws(hdr, i + 1); }
                }
                if i >= hdr.len() || hdr[i] != b'}' { return SafeTensors { valid: false, map }; }
                i += 1;

                if dtype == 0 || !has_off || data_end < data_start || data_end > payload_len {
                    return SafeTensors { valid: false, map };
                }
                if n_elems.saturating_mul(elem_sz) != (data_end - data_start) {
                    return SafeTensors { valid: false, map };
                }
                intervals.push((data_start, data_end));
                map.insert(name, TensorInfo { dtype, ndim, dim0, data_start, data_end });
            }

            i = skip_ws(hdr, i);
            if i >= hdr.len() { return SafeTensors { valid: false, map }; }
            if hdr[i] == b'}' { break; }
            if hdr[i] != b',' { return SafeTensors { valid: false, map }; }
            i = skip_ws(hdr, i + 1);
        }
    }

    // O(N log N) overlap check (exact parity with Flint's `st_parse`)
    intervals.sort_unstable();
    for w in intervals.windows(2) {
        if w[1].0 < w[0].1 {
            return SafeTensors { valid: false, map };
        }
    }

    SafeTensors { valid: true, map }
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let data = mmap_file(&path);

    let st_w = st_parse(data);
    let _ = st_w.map.get(b"model.layers.0.self_attn.q_proj.weight".as_slice());

    let t0 = Instant::now();
    let mut checksum: u64 = 0;
    for _ in 0..200 {
        let st = st_parse(data);
        if st.valid {
            checksum += st.map.len() as u64;
            for _ in 0..100 {
                let i0 = st.map[b"model.layers.0.self_attn.q_proj.weight".as_slice()];
                let i1 = st.map[b"model.layers.15.mlp.gate_proj.weight".as_slice()];
                let i2 = st.map[b"model.layers.31.self_attn.v_proj.weight".as_slice()];
                let i3 = st.map[b"model.layers.47.mlp.down_proj.weight".as_slice()];
                let i4 = st.map[b"model.layers.63.input_layernorm.weight".as_slice()];
                checksum += i0.data_end + i1.data_start + i2.dtype + i3.dim0 + i4.ndim;
            }
        }
    }
    let dt = t0.elapsed().as_nanos() as u64;

    println!("{}", checksum);
    println!("{}", dt);
}
'''


def main():
    tmp = tempfile.mkdtemp(prefix="flint_bench_realworld_")
    try:
        rustc_ver = subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=True).stdout.strip()
        print(f"Environment: {rustc_ver} | Apple Silicon ARM64 (macOS)")
        print("=" * 98)

        # Generate deterministic benchmark datasets
        vocab_path, bundle_path, bundle_100k_path, n_vocab, n_vocab_100k, corpus_bytes = build_realistic_corpus_and_vocab(tmp)
        st_path, n_tensors, st_hdr_bytes, st_total_bytes = build_realistic_safetensors(tmp)
        print(
            f"Datasets: vocab={n_vocab} & {n_vocab_100k:,} tokens | corpus={corpus_bytes / (1024*1024):.2f} MiB | "
            f"safetensors={n_tensors} tensors (hdr={st_hdr_bytes/1024:.1f} KiB, file={st_total_bytes/(1024*1024):.2f} MiB)"
        )
        print("=" * 98)

        # ---------------------------------------------------------------------
        # 1. BULK TOKENIZATION (cl100k_base CoreBPE, ~4 MiB corpus)
        # ---------------------------------------------------------------------
        tok_fl_src = os.path.join(REPO, "examples/bench_tokenizer.fl")
        tok_fl_bin = os.path.join(tmp, "bench_tok_fl")
        tok_rs_off_src = os.path.join(tmp, "bench_tok_official.rs")
        tok_rs_off_bin = os.path.join(tmp, "bench_tok_official")
        tok_rs_tun_src = os.path.join(tmp, "bench_tok_tuned.rs")
        tok_rs_tun_bin = os.path.join(tmp, "bench_tok_tuned")
        open(tok_rs_off_src, "w").write(RUST_TOK_OFFICIAL)
        open(tok_rs_tun_src, "w").write(RUST_TOK_TUNED)

        fl_tok_bld, _, _ = time_cmd([FLINT, "build", "--no-cache", tok_fl_src, "-o", tok_fl_bin], runs=5, warmup=1)
        rs_off_bld_o1, _, _ = time_cmd(
            ["rustc", "--edition=2024", "-C", "opt-level=1", tok_rs_off_src, "-o", tok_rs_off_bin + "_o1"],
            runs=3, warmup=1,
        )
        rs_off_bld, _, _ = time_cmd(
            ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", tok_rs_off_src, "-o", tok_rs_off_bin],
            runs=3, warmup=1,
        )
        rs_tun_bld, _, _ = time_cmd(
            ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", tok_rs_tun_src, "-o", tok_rs_tun_bin],
            runs=3, warmup=1,
        )

        fl_tok_wall, fl_tok_kern, fl_tok_vals = time_multi_out([tok_fl_bin, bundle_path], 3, runs=5, warmup=1)
        rs_off_wall, rs_off_kern, rs_off_vals = time_multi_out([tok_rs_off_bin, bundle_path], 3, runs=5, warmup=1)
        rs_tun_wall, rs_tun_kern, rs_tun_vals = time_multi_out([tok_rs_tun_bin, bundle_path], 3, runs=5, warmup=1)

        assert fl_tok_vals == rs_off_vals == rs_tun_vals, (
            f"TOKENIZER PARITY MISMATCH!\n"
            f"  Flint:         {fl_tok_vals}\n"
            f"  Rust official: {rs_off_vals}\n"
            f"  Rust tuned:    {rs_tun_vals}"
        )
        mb = corpus_bytes / (1024 * 1024)
        print(f"[1a] BULK TOKENIZATION (cl100k_base CoreBPE, 2,048 vocab, {mb:.2f} MiB, {fl_tok_vals[0]:,} tokens, fnv={fl_tok_vals[1]:#x})")
        print(f"    Flint (ARM64 SSA):     build {fl_tok_bld:6.1f} ms | wall {fl_tok_wall:6.2f} ms | kernel {fl_tok_kern:6.2f} ms ({mb/(fl_tok_kern/1e3):6.1f} MiB/s) | bin {os.path.getsize(tok_fl_bin)//1024:3d} KB")
        print(f"    Rust official CoreBPE: build {rs_off_bld:6.1f} ms | wall {rs_off_wall:6.2f} ms | kernel {rs_off_kern:6.2f} ms ({mb/(rs_off_kern/1e3):6.1f} MiB/s) | bin {os.path.getsize(tok_rs_off_bin)//1024:3d} KB")
        print(f"    Rust tuned CoreBPE:    build {rs_tun_bld:6.1f} ms | wall {rs_tun_wall:6.2f} ms | kernel {rs_tun_kern:6.2f} ms ({mb/(rs_tun_kern/1e3):6.1f} MiB/s) | bin {os.path.getsize(tok_rs_tun_bin)//1024:3d} KB")
        print(f"    -> vs Rust official: build {rs_off_bld/fl_tok_bld:.1f}x vs -O3 ({rs_off_bld_o1/fl_tok_bld:.1f}x vs -O1 {rs_off_bld_o1:.1f} ms) | kernel {rs_off_kern/fl_tok_kern:.2f}x | wall {rs_off_wall/fl_tok_wall:.2f}x")
        print(f"    -> vs Rust tuned:    build {rs_tun_bld/fl_tok_bld:.1f}x faster | kernel {rs_tun_kern/fl_tok_kern:.2f}x | wall {rs_tun_wall/fl_tok_wall:.2f}x")

        # 1b. Same 4 MiB corpus with cl100k_base-scale 100,256-token vocabulary (L2/L3 cache footprint)
        fl_100k_wall, fl_100k_kern, fl_100k_vals = time_multi_out([tok_fl_bin, bundle_100k_path], 3, runs=3, warmup=1)
        rs_off_100k_wall, rs_off_100k_kern, rs_off_100k_vals = time_multi_out([tok_rs_off_bin, bundle_100k_path], 3, runs=3, warmup=1)
        rs_tun_100k_wall, rs_tun_100k_kern, rs_tun_100k_vals = time_multi_out([tok_rs_tun_bin, bundle_100k_path], 3, runs=3, warmup=1)
        assert fl_100k_vals == rs_off_100k_vals == rs_tun_100k_vals, (
            f"100K TOKENIZER PARITY MISMATCH!\n  Flint: {fl_100k_vals}\n  Rust off: {rs_off_100k_vals}\n  Rust tun: {rs_tun_100k_vals}"
        )
        print(f"[1b] BULK TOKENIZATION (cl100k_base CoreBPE, 100,256 vocab, {mb:.2f} MiB, {fl_100k_vals[0]:,} tokens, fnv={fl_100k_vals[1]:#x})")
        print(f"    Flint (ARM64 SSA):     wall {fl_100k_wall:6.2f} ms | kernel {fl_100k_kern:6.2f} ms ({mb/(fl_100k_kern/1e3):6.1f} MiB/s)")
        print(f"    Rust official CoreBPE: wall {rs_off_100k_wall:6.2f} ms | kernel {rs_off_100k_kern:6.2f} ms ({mb/(rs_off_100k_kern/1e3):6.1f} MiB/s)")
        print(f"    Rust tuned CoreBPE:    wall {rs_tun_100k_wall:6.2f} ms | kernel {rs_tun_100k_kern:6.2f} ms ({mb/(rs_tun_100k_kern/1e3):6.1f} MiB/s)")
        print(f"    -> vs Rust official: kernel {rs_off_100k_kern/fl_100k_kern:.2f}x | wall {rs_off_100k_wall/fl_100k_wall:.2f}x")
        print(f"    -> vs Rust tuned:    kernel {rs_tun_100k_kern/fl_100k_kern:.2f}x | wall {rs_tun_100k_wall/fl_100k_wall:.2f}x")
        print("-" * 98)

        # ---------------------------------------------------------------------
        # 2. CONSTRAINED GRAMMAR MASK GENERATION (2,048-token TokTrie, 11,200 masks)
        # ---------------------------------------------------------------------
        gr_fl_src = os.path.join(REPO, "examples/bench_grammar.fl")
        gr_fl_bin = os.path.join(tmp, "bench_gr_fl")
        gr_rs_src = os.path.join(tmp, "bench_gr_rs.rs")
        gr_rs_bin = os.path.join(tmp, "bench_gr_rs")
        open(gr_rs_src, "w").write(RUST_GRAMMAR_BENCH)

        fl_gr_bld, _, _ = time_cmd([FLINT, "build", "--no-cache", gr_fl_src, "-o", gr_fl_bin], runs=5, warmup=1)
        rs_gr_bld_o1, _, _ = time_cmd(
            ["rustc", "--edition=2024", "-C", "opt-level=1", gr_rs_src, "-o", gr_rs_bin + "_o1"],
            runs=3, warmup=1,
        )
        rs_gr_bld, _, _ = time_cmd(
            ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", gr_rs_src, "-o", gr_rs_bin],
            runs=3, warmup=1,
        )

        fl_gr_wall, fl_gr_kern, fl_gr_vals = time_multi_out([gr_fl_bin, vocab_path], 3, runs=5, warmup=1)
        rs_gr_wall, rs_gr_kern, rs_gr_vals = time_multi_out([gr_rs_bin, vocab_path], 3, runs=5, warmup=1)

        assert fl_gr_vals == rs_gr_vals, (
            f"GRAMMAR MASK PARITY MISMATCH!\n"
            f"  Flint: {fl_gr_vals}\n"
            f"  Rust:  {rs_gr_vals}"
        )
        n_masks = 200 * (len(b'{"ok": true, "count": 42, "tag": "fast", "score": 99}') + 1)
        print(f"[2] GRAMMAR MASK GEN (TokTrie 2,049 tokens, {n_masks:,} masks, allowed_sum={fl_gr_vals[0]:,}, fnv={fl_gr_vals[1]:#x})")
        print(f"    Flint (ARM64 SSA):     build {fl_gr_bld:6.1f} ms | wall {fl_gr_wall:6.2f} ms | kernel {fl_gr_kern:6.2f} ms ({fl_gr_kern*1e3/n_masks:5.2f} us/mask) | bin {os.path.getsize(gr_fl_bin)//1024:3d} KB")
        print(f"    Rust (-O3 native):     build {rs_gr_bld:6.1f} ms | wall {rs_gr_wall:6.2f} ms | kernel {rs_gr_kern:6.2f} ms ({rs_gr_kern*1e3/n_masks:5.2f} us/mask) | bin {os.path.getsize(gr_rs_bin)//1024:3d} KB")
        print(f"    -> Ratio (Rust/Flint): build {rs_gr_bld/fl_gr_bld:.1f}x vs -O3 ({rs_gr_bld_o1/fl_gr_bld:.1f}x vs -O1 {rs_gr_bld_o1:.1f} ms) | kernel {rs_gr_kern/fl_gr_kern:.2f}x | wall {rs_gr_wall/fl_gr_wall:.2f}x")
        print("-" * 98)

        # ---------------------------------------------------------------------
        # 3. BULK SAFETENSORS PARSE + VALIDATION + LOOKUP (640 tensors, 200 parses, 100k lookups)
        # ---------------------------------------------------------------------
        st_fl_src = os.path.join(REPO, "examples/bench_safetensors.fl")
        st_fl_bin = os.path.join(tmp, "bench_st_fl")
        st_rs_src = os.path.join(tmp, "bench_st_rs.rs")
        st_rs_bin = os.path.join(tmp, "bench_st_rs")
        open(st_rs_src, "w").write(RUST_SAFETENSORS_BENCH)

        fl_st_bld, _, _ = time_cmd([FLINT, "build", "--no-cache", st_fl_src, "-o", st_fl_bin], runs=5, warmup=1)
        rs_st_bld_o1, _, _ = time_cmd(
            ["rustc", "--edition=2024", "-C", "opt-level=1", st_rs_src, "-o", st_rs_bin + "_o1"],
            runs=3, warmup=1,
        )
        rs_st_bld, _, _ = time_cmd(
            ["rustc", "--edition=2024", "-C", "opt-level=3", "-C", "target-cpu=native", st_rs_src, "-o", st_rs_bin],
            runs=3, warmup=1,
        )

        fl_st_wall, fl_st_kern, fl_st_vals = time_multi_out([st_fl_bin, st_path], 2, runs=5, warmup=1)
        rs_st_wall, rs_st_kern, rs_st_vals = time_multi_out([st_rs_bin, st_path], 2, runs=5, warmup=1)

        assert fl_st_vals == rs_st_vals, (
            f"SAFETENSORS PARITY MISMATCH!\n"
            f"  Flint: {fl_st_vals}\n"
            f"  Rust:  {rs_st_vals}"
        )
        print(f"[3] SAFETENSORS PARSE + VALIDATE + LOOKUP (640 tensors x 200 parses + 100k lookups, cs={fl_st_vals[0]})")
        print(f"    Flint (ARM64 SSA):     build {fl_st_bld:6.1f} ms | wall {fl_st_wall:6.2f} ms | kernel {fl_st_kern:6.2f} ms ({fl_st_kern/200:.3f} ms/parse) | bin {os.path.getsize(st_fl_bin)//1024:3d} KB")
        print(f"    Rust (-O3 native):     build {rs_st_bld:6.1f} ms | wall {rs_st_wall:6.2f} ms | kernel {rs_st_kern:6.2f} ms ({rs_st_kern/200:.3f} ms/parse) | bin {os.path.getsize(st_rs_bin)//1024:3d} KB")
        print(f"    -> Ratio (Rust/Flint): build {rs_st_bld/fl_st_bld:.1f}x vs -O3 ({rs_st_bld_o1/fl_st_bld:.1f}x vs -O1 {rs_st_bld_o1:.1f} ms) | kernel {rs_st_kern/fl_st_kern:.2f}x | wall {rs_st_wall/fl_st_wall:.2f}x")
        print("=" * 98)
        print("ALL 3 REAL-WORLD BENCHMARKS PASSED WITH 100% EXACT CHECKSUM / BITMASK / TOKEN PARITY.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
