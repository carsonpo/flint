use base64::{Engine as _, engine::general_purpose::STANDARD};
use rustc_hash::FxHashMap;
use std::ffi::CString;
use std::os::raw::{c_int, c_void};
use std::time::Instant;
use tiktoken_rs::CoreBPE;

unsafe extern "C" {
    fn open(path: *const i8, oflag: c_int, ...) -> c_int;
    fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        off: i64,
    ) -> *mut c_void;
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

const CL100K_PAT: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const O200K_PAT: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+"
);

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let is_o200k = args.iter().any(|a| a == "--o200k");
    let path = args.iter().skip(1).find(|a| !a.starts_with("--")).unwrap().clone();
    let data = mmap_file(&path);
    let vocab_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    let vocab_slice = &data[8..8 + vocab_len];
    let corpus_str = std::str::from_utf8(&data[8 + vocab_len..]).unwrap();

    let mut encoder: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
    for line in vocab_slice.split(|&b| b == b'\n') {
        if line.is_empty() {
            continue;
        }
        if let Some(sp) = line.iter().position(|&b| b == b' ') {
            let tok = STANDARD.decode(&line[..sp]).unwrap();
            let rank: u32 = std::str::from_utf8(&line[sp + 1..])
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            encoder.insert(tok, rank);
        }
    }
    let special: FxHashMap<String, u32> = FxHashMap::default();
    let pat = if is_o200k { O200K_PAT } else { CL100K_PAT };
    let bpe = CoreBPE::new(encoder, special, pat).unwrap();

    // Warmup
    let warm_end = corpus_str.len().min(4096);
    let _ = bpe.encode_ordinary(&corpus_str[..warm_end]);

    let t0 = Instant::now();
    let ids = bpe.encode_ordinary(corpus_str);
    let dt = t0.elapsed().as_nanos() as u64;

    let mut h: u64 = 0xcbf29ce484222325;
    for &tid in &ids {
        h = (h ^ (tid as u64)).wrapping_mul(0x100000001b3);
    }
    println!("{}", ids.len());
    println!("{}", h);
    println!("{}", dt);
}
