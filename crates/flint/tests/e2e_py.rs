//! End-to-end tests for direct shared library emission (`--emit cdylib`) and
//! zero-boilerplate PEP-484 typed Python bindings (`--emit py`).

use std::path::PathBuf;
use std::process::Command;

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("flint_e2e_py_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn e2e_py_scalars_slices_structs_handles_and_zero_copy() {
    let dir = temp_test_dir("full");

    let kernel_src = r#"
struct VecStats {
  count: u64,
  signed_delta: i64,
  checksum: u64,
  scale: f64,
  gain_f32: f32,
  flagged: bool,
}

linear struct AccumHandle {
  nums: Buf<u64>,
  bytes: Buf<u8>,
  seed: u64,
}

fn internal_mix(x: u64) -> u64 {
  let tag: Slice<u8> = "flint-py-kernel"
  let mut acc = x * 3 + tag.len
  let idx: usize = 0
  if idx < tag.len {
    acc = acc + (tag[idx] as u64)
  }
  acc
}

@export fn scalar_ops(a: u8, b: u32, c: u64, d: i64, f: f64, g: f32, flag: bool) -> f64 {
  let base: u64 = (a as u64) + (b as u64) + c
  let mut res: f64 = (base as f64) + (d as f64) + f + (g as f64)
  if flag {
    res = res * 2.0
  }
  res
}

@export fn is_even_u64(x: u64) -> bool {
  (x & 1) == 0
}

@export fn count_byte(data: Slice<u8>, target: u8) -> u64 {
  let mut hits: u64 = 0
  for i in 0..data.len {
    if data[i] == target {
      hits = hits + 1
    }
  }
  hits
}

@export fn dot_f64(a: Slice<f64>, b: Slice<f64>) -> f64 {
  let mut n = a.len
  if b.len < n {
    n = b.len
  }
  let mut acc: f64 = 0.0
  for i in 0..n {
    if i < a.len && i < b.len {
      acc = acc + a[i] * b[i]
    }
  }
  acc
}

@export fn dot_f32(a: Slice<f32>, b: Slice<f32>) -> f32 {
  let mut n = a.len
  if b.len < n {
    n = b.len
  }
  let mut acc: f32 = 0.0
  for i in 0..n {
    if i < a.len && i < b.len {
      acc = acc + a[i] * b[i]
    }
  }
  acc
}

@export fn sum_u32(xs: Slice<u32>) -> u64 {
  let mut acc: u64 = 0
  for i in 0..xs.len {
    acc = acc + (xs[i] as u64)
  }
  acc
}

@export fn sum_u64(xs: Slice<u64>) -> u64 {
  let mut acc: u64 = 0
  for i in 0..xs.len {
    acc = acc + xs[i]
  }
  acc
}

@export fn eval_stats(xs: Slice<u8>, delta: i64, gain: f64, gain_f32: f32, flag: bool) -> VecStats {
  let mut sum: u64 = 0
  for i in 0..xs.len {
    sum = sum + (xs[i] as u64)
  }
  VecStats {
    count: xs.len,
    signed_delta: delta - 10,
    checksum: internal_mix(sum),
    scale: gain * 2.5,
    gain_f32: gain_f32 + 0.5,
    flagged: flag,
  }
}

@export fn bump_stats(inout st: VecStats, extra: u64) {
  st.count = st.count + extra
  st.scale = st.scale + 1.0
  st.flagged = !st.flagged
}

@export fn accum_new(seed: u64) -> AccumHandle {
  provide { Alloc } {
    let nums = BufU64::new()
    let bytes = BufU8::new()
    AccumHandle { nums: nums, bytes: bytes, seed: seed }
  }
}

@export fn accum_push(inout h: AccumHandle, val: u64, chunk: Slice<u8>) {
  provide { Alloc } {
    h.nums.push(val)
    h.bytes.extend_slice(chunk)
  }
}

@export fn accum_digest(h: AccumHandle) -> u64 {
  let mut acc = h.seed
  for i in 0..h.nums.len {
    acc = acc + h.nums[i] * 13
  }
  for i in 0..h.bytes.len {
    acc = acc + (h.bytes[i] as u64)
  }
  internal_mix(acc)
}

@export fn accum_free(move h: AccumHandle) {
  provide { Alloc } {
    h.nums.free()
    h.bytes.free()
    consume(move h)
  }
}
"#;

    let kernel_fl = dir.join("kernel.fl");
    let kernel_py = dir.join("kernel.py");
    let kernel_dylib = dir.join("_kernel.dylib");
    std::fs::write(&kernel_fl, kernel_src).unwrap();

    let out = Command::new(flint_bin())
        .args([
            "build",
            "--emit",
            "py",
            kernel_fl.to_str().unwrap(),
            "-o",
            kernel_py.to_str().unwrap(),
        ])
        .output()
        .expect("run flint build --emit py");
    assert!(
        out.status.success(),
        "flint build --emit py failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(kernel_py.exists(), "kernel.py must be emitted");
    assert!(kernel_dylib.exists(), "_kernel.dylib must be emitted next to kernel.py");

    // Exercise every feature live from Python 3!
    let py_test = format!(
        r#"
import array, ctypes, math, sys
sys.path.insert(0, {dir_str:?})
import kernel

# 1. Scalars + floats + bools + signed i64
val = kernel.scalar_ops(5, 100, 1000, -50, 1.5, 2.25, True)
assert math.isclose(val, (5 + 100 + 1000 - 50 + 1.5 + 2.25) * 2.0, rel_tol=1e-6), val
val2 = kernel.scalar_ops(5, 100, 1000, -50, 1.5, 2.25, False)
assert math.isclose(val2, 5 + 100 + 1000 - 50 + 1.5 + 2.25, rel_tol=1e-6), val2
assert kernel.is_even_u64(42) is True
assert kernel.is_even_u64(43) is False

# 2. Zero-copy Slice<u8> across bytes (with embedded NUL), bytearray, memoryview slice, array('B')
raw_bytes = b"ab\x00cd\nab\nab\n"
assert kernel.count_byte(raw_bytes, ord('\n')) == 3
assert kernel.count_byte(raw_bytes, 0) == 1
assert kernel.count_byte(b"", ord('a')) == 0

ba = bytearray(b"xxaxxa")
assert kernel.count_byte(ba, ord('a')) == 2
ba[0] = ord('a')
assert kernel.count_byte(ba, ord('a')) == 3
mv_slice = memoryview(raw_bytes)[3:10] # b"cd\nab\na"
assert kernel.count_byte(mv_slice, ord('\n')) == 2
arr_u8 = array.array("B", [1, 7, 2, 7, 7])
assert kernel.count_byte(arr_u8, 7) == 3

# 3. Zero-copy Slice<f64>, Slice<f32>, Slice<u32>, Slice<u64> + __array_interface__
a64 = array.array("d", [1.5, -2.0, 3.25, 4.0])
b64 = array.array("d", [2.0, 0.5, 4.0, -1.0])
assert math.isclose(kernel.dot_f64(a64, b64), 1.5*2.0 + (-2.0)*0.5 + 3.25*4.0 + 4.0*(-1.0), rel_tol=1e-12)
# Sliced memoryview of array('d') -> zero-copy offset pointer!
assert math.isclose(kernel.dot_f64(memoryview(a64)[1:3], memoryview(b64)[1:3]), (-2.0)*0.5 + 3.25*4.0, rel_tol=1e-12)
assert kernel.dot_f64(array.array("d"), array.array("d")) == 0.0

a32 = array.array("f", [1.5, -4.0, 3.0])
b32 = array.array("f", [2.0, 0.5, 3.0])
assert math.isclose(kernel.dot_f32(a32, b32), 10.0, rel_tol=1e-6)

a_u32 = array.array("I", [10, 20, 30, 40])
assert kernel.sum_u32(a_u32) == 100
a_u64 = array.array("Q", [1 << 40, 2, 3])
assert kernel.sum_u64(a_u64) == (1 << 40) + 5

# Simulate NumPy ndarray via __array_interface__ (zero-copy, no numpy dependency!)
class FakeNdArray:
    def __init__(self, c_arr, typestr):
        self._buf = c_arr
        self.__array_interface__ = {{
            "shape": (len(c_arr),),
            "typestr": typestr,
            "data": (ctypes.addressof(c_arr), False),
            "version": 3,
        }}

fa = FakeNdArray((ctypes.c_double * 3)(2.0, 3.0, 5.0), "<f8")
fb = FakeNdArray((ctypes.c_double * 3)(7.0, 11.0, 13.0), "<f8")
assert math.isclose(kernel.dot_f64(fa, fb), 14.0 + 33.0 + 65.0, rel_tol=1e-12)

# Verify dtype mismatch & non-contiguous rejection
try:
    kernel.dot_f64(a32, b64)
    raise AssertionError("expected TypeError for f32 passed to Slice<f64>")
except TypeError:
    pass

try:
    kernel.count_byte(memoryview(b"abcdef")[::2], ord('a'))
    raise AssertionError("expected BufferError for non-contiguous memoryview")
except BufferError:
    pass

# 4. POD Structs (return, field access, __eq__, __repr__, inout mutation in place!)
st = kernel.eval_stats(b"ABC", -5, 3.0, 1.25, True)
assert st.count == 3
assert st.signed_delta == -15
exp_sum = ord('A') + ord('B') + ord('C')
assert st.checksum == exp_sum * 3 + len(b"flint-py-kernel") + ord('f')
assert math.isclose(st.scale, 7.5, rel_tol=1e-12)
assert math.isclose(st.gain_f32, 1.75, rel_tol=1e-6)
assert st.flagged is True
assert "VecStats(" in repr(st)
assert st == kernel.VecStats(
    count=3,
    signed_delta=-15,
    checksum=st.checksum,
    scale=7.5,
    gain_f32=1.75,
    flagged=True,
)

kernel.bump_stats(st, 7)
assert st.count == 10
assert math.isclose(st.scale, 8.5, rel_tol=1e-12)
assert st.flagged is False

# 5. Linear Handle with context manager (`with`) + double-free protection + post-close guard
with kernel.accum_new(42) as h:
    assert not h.closed
    kernel.accum_push(h, 10, b"abc")
    kernel.accum_push(h, 25, b"XYZ")
    dig = kernel.accum_digest(h)
    exp_acc = 42 + 10*13 + 25*13 + sum(b"abcXYZ")
    exp_dig = exp_acc * 3 + len(b"flint-py-kernel") + ord('f')
    assert dig == exp_dig, (dig, exp_dig)
assert h.closed
try:
    kernel.accum_digest(h)
    raise AssertionError("expected ValueError on closed handle")
except ValueError:
    pass

# Explicit free function marks handle closed so __del__ never double-frees
h2 = kernel.accum_new(7)
kernel.accum_push(h2, 3, b"z")
kernel.accum_free(h2)
assert h2.closed
del h2

# Docstrings & __all__
assert "dot_f64" in kernel.__all__
assert "VecStats" in kernel.__all__
assert "AccumHandle" in kernel.__all__
assert "Slice<f64>" in (kernel.dot_f64.__doc__ or "")

print("PY_FULL_OK")
"#,
        dir_str = dir.to_str().unwrap()
    );

    let run = Command::new("python3")
        .args(["-c", &py_test])
        .output()
        .expect("run python3");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run.status.success(),
        "python3 test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "PY_FULL_OK");
}

#[test]
fn e2e_py_multiple_modules_no_symbol_collision_and_cdylib() {
    let dir = temp_test_dir("multi");

    let mod_a_src = r#"
fn internal_mix(x: u64) -> u64 {
  let tag: Slice<u8> = "alpha"
  x * 3 + tag.len
}

@export fn alpha_eval(xs: Slice<u8>, k: u64) -> u64 {
  provide { Alloc } {
    let mut b = BufU64::new()
    b.push(k)
    b.push(xs.len)
    let mut sum: u64 = 0
    for i in 0..b.len {
      sum = sum + b[i]
    }
    let res = internal_mix(sum)
    b.free()
    res
  }
}
"#;

    let mod_b_src = r#"
fn internal_mix(x: u64) -> u64 {
  let tag: Slice<u8> = "beta-different"
  x * 11 + tag.len
}

@export fn beta_eval(xs: Slice<u8>, k: u64) -> u64 {
  provide { Alloc } {
    let mut b = BufU64::new()
    b.push(k)
    b.push(xs.len)
    let mut sum: u64 = 0
    for i in 0..b.len {
      sum = sum + b[i]
    }
    let res = internal_mix(sum)
    b.free()
    res
  }
}
"#;

    let a_fl = dir.join("mod_a.fl");
    let b_fl = dir.join("mod_b.fl");
    let a_py = dir.join("mod_a.py");
    let b_py = dir.join("mod_b.py");
    let a_cdylib = dir.join("libmod_a.dylib");
    std::fs::write(&a_fl, mod_a_src).unwrap();
    std::fs::write(&b_fl, mod_b_src).unwrap();

    for args in [
        vec!["build", "--emit", "py", a_fl.to_str().unwrap(), "-o", a_py.to_str().unwrap()],
        vec!["build", "--emit", "py", b_fl.to_str().unwrap(), "-o", b_py.to_str().unwrap()],
        vec!["build", "--emit", "cdylib", a_fl.to_str().unwrap(), "-o", a_cdylib.to_str().unwrap()],
    ] {
        let out = Command::new(flint_bin()).args(&args).output().expect("flint build");
        assert!(
            out.status.success(),
            "flint {:?} failed:\nstdout: {}\nstderr: {}",
            args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let py_code = format!(
        r#"
import ctypes, sys
sys.path.insert(0, {dir_str:?})
import mod_a, mod_b

# Both modules have an internal `internal_mix` with different math + rodata + malloc/free!
ra = mod_a.alpha_eval(b"1234", 10)
rb = mod_b.beta_eval(b"1234", 10)
assert ra == (10 + 4) * 3 + 5, ra
assert rb == (10 + 4) * 11 + 14, rb

# Also verify standalone --emit cdylib loaded directly via ctypes.CDLL
raw = ctypes.CDLL({cdylib_str:?})
raw.alpha_eval.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64]
raw.alpha_eval.restype = ctypes.c_uint64
assert raw.alpha_eval(b"1234", 4, 10) == ra

print("MULTI_OK")
"#,
        dir_str = dir.to_str().unwrap(),
        cdylib_str = a_cdylib.to_str().unwrap()
    );

    let run = Command::new("python3")
        .args(["-c", &py_code])
        .output()
        .expect("run python3");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run.status.success(),
        "python3 multi-module test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "MULTI_OK");
}

#[test]
fn e2e_py_cross_emit_x86_64_linux() {
    let dir = temp_test_dir("x64");
    let src = r#"
@export fn add_mul(a: u64, b: u64, c: u64) -> u64 {
  a * b + c
}

@export fn dot_f64(a: Slice<f64>, b: Slice<f64>) -> f64 {
  let mut n = a.len
  if b.len < n {
    n = b.len
  }
  let mut acc: f64 = 0.0
  for i in 0..n {
    if i < a.len && i < b.len {
      acc = acc + a[i] * b[i]
    }
  }
  acc
}
"#;
    let fl = dir.join("x64_mod.fl");
    let py = dir.join("x64_mod.py");
    let so = dir.join("_x64_mod.so");
    std::fs::write(&fl, src).unwrap();

    let out = Command::new(flint_bin())
        .args([
            "build",
            "--target",
            "x86_64-linux",
            "--emit",
            "py",
            fl.to_str().unwrap(),
            "-o",
            py.to_str().unwrap(),
        ])
        .output()
        .expect("flint build --target x86_64-linux --emit py");
    assert!(
        out.status.success(),
        "cross-emit failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(py.exists(), "x64_mod.py must exist");
    assert!(so.exists(), "_x64_mod.so must exist");

    // Verify ELF64 ET_DYN header
    let bytes = std::fs::read(&so).unwrap();
    assert_eq!(&bytes[0..4], b"\x7fELF");
    assert_eq!(bytes[4], 2); // 64-bit
    assert_eq!(u16::from_le_bytes([bytes[16], bytes[17]]), 3); // ET_DYN
    assert_eq!(u16::from_le_bytes([bytes[18], bytes[19]]), 62); // EM_X86_64

    // Verify generated Python module compiles cleanly
    let chk = Command::new("python3")
        .args(["-m", "py_compile", py.to_str().unwrap()])
        .output()
        .expect("py_compile");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        chk.status.success(),
        "py_compile failed: {}",
        String::from_utf8_lossy(&chk.stderr)
    );
}
