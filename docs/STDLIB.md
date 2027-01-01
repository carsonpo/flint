# Standard library

Import a module with `use`. To see all functions in a module, open its source file. Each module is Flint source.

| Module | Contents |
|---|---|
| [`std/string.fl`](TEXT.md) | Text that can grow, formatting, and functions that examine text. |
| [`std/collections/`](COLLECTIONS.md) | Maps, sets, queues, heaps, trees and lists. |
| [`std/sort.fl`](COLLECTIONS.md#sort-and-search) | Sort and binary search. |
| [`std/io.fl`](FILES.md#read-and-write-text) | Standard input and output. |
| [`std/fs.fl`](FILES.md#files) | Files, directories and paths. |
| [`std/env.fl`](FILES.md#arguments-and-environment) | Arguments, environment variables and time. |
| [`std/process.fl`](FILES.md#start-another-program) | Other programs. |
| [`std/json.fl`](JSON.md) | JSON reader and writer. |
| [`std/http.fl`](NETWORK.md#send-an-http-request) | HTTP client and server. |
| [`std/ws.fl`](NETWORK.md#websocket) | WebSocket client and server. |
| [`std/tls.fl`](NETWORK.md#tls) | TLS client. |
| [`std/net.fl`](NETWORK.md#tcp) | TCP connections, and an event loop. |
| [`std/sync.fl`](THREADS.md#channels) | Channels, mutexes and other locks. |
| [`std/compress/`](#compression) | Zstandard, Brotli, DEFLATE, gzip, LZ4 and ZIP. |
| [`std/image/`](#images) | PNG and JPEG. |
| [`std/math.fl`](#math) | Trigonometry, logarithms, powers and constants. |
| [`std/utf8.fl`](#utf-8-and-base64) | UTF-8 validation, encoding and decoding. |
| [`std/base64.fl`](#utf-8-and-base64) | Base64 encoder and decoder. |
| [`std/hash.fl`](#hashes) | FNV-1a, SipHash-2-4 and a 64-bit mixer. |
| [`std/arena.fl`](#names) | A table that gives each name a number. |

Files, processes, network and threads do not work on WebAssembly. The other modules work on all targets.

## Math

The functions take and return `f64`. They are Flint source, and they do not call the C library.

```flint
use "std/math.fl" as math

test "math" {
  check math::pow(2.0, 10.0) == 1024.0
  check abs(math::sin(math::PI)) < 0.000001
  check floor(-1.5) == -2.0
}
```

| Group | Names |
|---|---|
| Trigonometry | `sin` `cos` `tan` `asin` `acos` `atan` `atan2` |
| Powers and logarithms | `pow` `exp` `exp2` `ln` `log2` `log10` `hypot` |
| Other | `is_nan` `is_inf` `copysign` `clamp_f64` `lerp` |
| Constants | `PI` `TAU` `E` `SQRT_2` `FRAC_PI_2` `FRAC_PI_4` `LN_2` `LN_10` |

`sqrt`, `abs`, `min`, `max`, `fma`, `floor`, `ceil`, `round` and `trunc` are built in. You do not import them. `fma(a, b, c)` calculates `a * b + c` and rounds one time. On WebAssembly it rounds two times, because WebAssembly has no such instruction.

## Names

`sym_arena_intern` gives the same number for the same text. Then you can compare numbers and not text.

```flint
use "std/arena.fl"

test "names" {
  provide { Alloc } {
    let mut names = sym_arena_new(16)
    let a = sym_arena_intern(inout names, "width")
    let b = sym_arena_intern(inout names, "height")
    let c = sym_arena_intern(inout names, "width")
    check a == c
    check a != b
    sym_arena_free(move names)
  }
}
```

## Hashes

`std/hash.fl` has fast non-cryptographic hashes (`fnv1a_64(bytes)`, `mix64(n)`), keyed `siphash24_u64(k0, k1, n)`, and pure-Flint FIPS 180-4 **SHA-256** (`0` `Unsafe`, zero heap allocation for digest computation):

- One-shot: `sha256(data: Slice<u8>) -> [32]u8` and `sha256_hex(data: Slice<u8>) -> StrBuf`
- Streaming: `Sha256::new()`, `h.update(chunk)`, `h.finalize() -> [32]u8`, `h.finalize_hex() -> StrBuf`

```flint
use "std/hash.fl"
use "std/string.fl"

test "sha256" {
  provide { Alloc } {
    let mut h = Sha256::new()
    h.update("ab")
    h.update("c")
    let hex = h.finalize_hex()
    check str_eq(hex.as_slice(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
  }
}
```

## UTF-8 and Base64

```flint
use "std/utf8.fl"
use "std/base64.fl"
use "std/bytes.fl"

test "text" {
  check utf8_is_valid("naïve")
  check utf8_count_chars("naïve") == 5
  provide { Alloc } {
    let e = base64_encode("flint")
    check slice_eq(bytes_as_slice(e), "ZmxpbnQ=")
    bytes_free(move e)
  }
}
```

## Compression

Each function returns a [`Result`](RESULTS.md) with the new bytes.

```flint
use "std/compress/zstd.fl"

fn round_trip(text: Slice<u8>) -> Result<usize, u32> with { Alloc } {
  let packed = zstd_compress(text)?
  defer { packed.free() }
  let again = zstd_decompress(packed.as_slice())?
  let n = again.len
  again.free()
  Ok(n)
}

test "zstandard" {
  provide { Alloc } {
    if let Ok(n) = round_trip("hello hello hello") { check n == 17 }
  }
}
```

| Format | File in `std/compress/` | Functions |
|---|---|---|
| Zstandard | `zstd.fl` | `zstd_compress(src)`, `zstd_decompress(src)` |
| Brotli | `brotli.fl` | `brotli_compress(src)`, `brotli_decompress(src)` |
| gzip | `deflate.fl` | `gzip_compress_result(src, level)`, `gzip_decompress_result(src)` |
| zlib | `deflate.fl` | `zlib_compress_result(src, level)`, `zlib_decompress_result(src)` |
| DEFLATE | `deflate.fl` | `deflate_compress_result(src, level)`, `deflate_decompress_result(src)` |
| LZ4 frame | `lz4.fl` | `lz4_compress_frame_result(src)`, `lz4_decompress_frame_result(src)` |
| ZIP | `zip.fl` | `zip_open_result(data)`, `zip_find_option(...)`, `zip_extract(...)`, `zip_writer_new(level)` |

`level` is a number from 0 to 9. Zstandard and Brotli have no levels.

A small file can become very large when you decompress it. These functions do not have a limit for the size of the result. Do not use them for data that you do not trust, unless you examine the size first.

## Images

An encoder takes the pixels, the width and the height. JPEG also takes a quality from 1 to 100. A decoder puts the size in an info struct and returns the pixels.

```flint
use "std/image/png.fl"
use "std/image/jpeg.fl"

fn png_to_jpeg(file: Slice<u8>) -> Result<Buf<u8>, u32> with { Alloc } {
  let mut info = png_info_empty()
  let pixels = png_decode_result(file, inout info)?
  defer { pixels.free() }
  encode_jpeg_rgba(pixels.as_slice(), info.w, info.h, 85)
}

test "bad input is not an image" {
  provide { Alloc } {
    check png_to_jpeg("not a png").is_err()
  }
}
```

| Format | Functions |
|---|---|
| PNG | `png_decode_result(src, inout info)`, `png_encode_rgba_result(px, w, h)`, `png_encode_rgb_result(px, w, h)` |
| JPEG | `decode_jpeg(src, inout info)`, `jpeg_decode_rgb(src, inout info)`, `encode_jpeg_rgba(px, w, h, q)`, `encode_jpeg(px, w, h, q)` |

`encode_jpeg` takes RGB pixels. `decode_jpeg` and `png_decode_result` return RGBA pixels, 4 bytes for each pixel.

## Older modules

`std/vec.fl`, `std/bytes.fl`, `std/map.fl` and `std/thread.fl` continue to work. For new code, use `Buf<T>`, `StrBuf`, `HashMap` and `std/sync.fl`. `std/mem.fl` is for raw memory, and each function needs `Unsafe`.

## Packages

Packages are larger libraries in the same repository. To use one, put it in [`flint.toml`](LANGUAGE.md#modules).

| Package | Use |
|---|---|
| `tokenizer` | Encode and decode text for language models. It reads tiktoken and Hugging Face files. |
| `safetensors` | Read and validate the header of a safetensors file. |
| `grammar` | Calculate which tokens a language model can write next, for a JSON schema or a regular expression. |

```flint
use "../packages/tokenizer/bpe.fl"
use "std/vec.fl"

test "encode bytes" {
  provide { Alloc } {
    let mut t = tok_new()
    tok_add_all_single_bytes(inout t)
    let ids = tok_encode(t, "hi")
    check ids.len == 2
    vec32_free(move ids)
    tok_free(move t)
  }
}
```
