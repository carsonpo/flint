// `verified-alternatives simd` prints the same rows as bench_simd.fl. `simd std` uses only Rust's standard library for UTF-8.
// `verified-alternatives open <file.safetensors>` prints <tensors> <ns per open> for the official crate.
use std::hint::black_box;
use std::time::Instant;

fn mmap(path: &str) -> &'static [u8] {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn mmap(a: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    }
    let f = std::fs::File::open(path).unwrap();
    let n = f.metadata().unwrap().len() as usize;
    unsafe {
        let p = mmap(std::ptr::null_mut(), n, 1, 2, f.as_raw_fd(), 0);
        assert!(p as isize != -1);
        std::slice::from_raw_parts(p, n)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args[1] == "open" {
        let raw = mmap(&args[2]);
        let (reps, mut n, mut t0) = (1000u64, 0, Instant::now());
        for r in 0..reps + 100 {
            if r == 100 {
                t0 = Instant::now();
            }
            let st = safetensors::SafeTensors::deserialize(black_box(raw)).unwrap();
            n = black_box(&st).len();
        }
        println!("{n}\n{}", t0.elapsed().as_nanos() as u64 / reps);
        return;
    }
    let std_utf8 = args.get(2).is_some();
    let utf8 = |b: &[u8]| if std_utf8 { std::str::from_utf8(b).is_ok() } else { simdutf8::basic::from_utf8(b).is_ok() };
    for n in [31usize, 256, 4096, 65536] {
        let mut buf: Vec<u8> = (0..n).map(|i| 97 + (i % 20) as u8).collect();
        let unit = "caf\u{e9}\u{6f22}\u{5b57} ".as_bytes();
        let mut mixed: Vec<u8> = (0..n).map(|i| if i < n - n % 12 { unit[i % 12] } else { 97 }).collect();
        let reps = 400_000_000 / (n as u64 + 200) + 1;
        let mut sink = 0u64;
        for kernel in 0..6 {
            let t0 = Instant::now();
            for r in 0..reps {
                buf[0] = 97 + (r & 1) as u8;
                mixed[0] = 97 + (r & 1) as u8;
                let b = black_box(if kernel == 5 { &mixed[..] } else { &buf[..] });
                sink += match kernel {
                    0 => b.is_ascii() as u64,
                    1 => memchr::memchr(34, b).unwrap_or(n) as u64,
                    2 => memchr::memchr2(34, 92, b).unwrap_or(n) as u64,
                    3 => bytecount::count(b, 101) as u64,
                    _ => utf8(b) as u64,
                };
            }
            println!("{}", t0.elapsed().as_nanos() as u64 * 1000 / reps);
        }
        println!("{sink}");
    }
}
