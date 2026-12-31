use base64::{Engine as _, engine::general_purpose::STANDARD};
use llguidance::api::{GrammarInit, ParserLimits, TopLevelGrammar};
use llguidance::{Logger, Matcher, ParserFactory};
use serde_json::json;
use std::ffi::CString;
use std::os::raw::{c_int, c_void};
use std::sync::Arc;
use std::time::Instant;
use toktrie::{ApproximateTokEnv, InferenceCapabilities, TokEnv, TokRxInfo, TokTrie};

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

#[inline(always)]
fn hash_svob_u64(vob: &toktrie::SimpleVob, n_u64_words: usize, mut h: u64) -> u64 {
    let u32s = vob.as_slice();
    for wi in 0..n_u64_words {
        let lo = u32s.get(wi * 2).copied().unwrap_or(0) as u64;
        let hi = u32s.get(wi * 2 + 1).copied().unwrap_or(0) as u64;
        let w = lo | (hi << 32);
        h = (h ^ w).wrapping_mul(0x100000001b3);
    }
    h
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let reps: usize = args
        .iter()
        .find_map(|a| a.strip_prefix("--reps=").and_then(|s| s.parse().ok()))
        .unwrap_or(200);
    let path = args.iter().skip(1).find(|a| !a.starts_with("--")).unwrap().clone();
    let vocab_data = mmap_file(&path);

    let mut pairs: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut max_rank: usize = 0;
    for line in vocab_data.split(|&b| b == b'\n') {
        if line.is_empty() {
            continue;
        }
        if let Some(sp) = line.iter().position(|&b| b == b' ') {
            let tok = STANDARD.decode(&line[..sp]).unwrap();
            let rank: usize = std::str::from_utf8(&line[sp + 1..])
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            if rank > max_rank {
                max_rank = rank;
            }
            pairs.push((rank, tok));
        }
    }
    let eos_id: u32 = (max_rank + 1) as u32;
    let vocab_size: u32 = eos_id + 1;
    let mut words: Vec<Vec<u8>> = vec![Vec::new(); vocab_size as usize];
    let mut byte_tok = [u32::MAX; 256];
    for (rank, tok) in pairs {
        if tok.len() == 1 {
            byte_tok[tok[0] as usize] = rank as u32;
        }
        words[rank] = tok;
    }

    let info = TokRxInfo::new(vocab_size, eos_id);
    let trie = TokTrie::from(&info, &words);
    let tok_env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
    let factory = ParserFactory::new_simple(&tok_env).unwrap();

    // Exact same schema & formatting options used in `bench_grammar.fl`
    let schema = json!({
        "type": "object",
        "required": ["ok", "count", "tag", "score"],
        "additionalProperties": false,
        "properties": {
            "ok": {"type": "boolean"},
            "count": {"type": "integer"},
            "tag": {"type": "string", "enum": ["fast", "safe"]},
            "score": {"type": "integer"}
        },
        "x-guidance": {
            "whitespace_flexible": false,
            "item_separator": ", ",
            "key_separator": ": "
        }
    });

    let mut matcher = Matcher::new(factory.create_parser_from_init_ext(
        GrammarInit::Serialized(TopLevelGrammar::from_json_schema(schema)),
        Logger::new(0, 0),
        InferenceCapabilities::default(),
        ParserLimits::default(),
    ));

    let sample = b"{\"ok\": true, \"count\": 42, \"tag\": \"fast\", \"score\": 99}";
    let n_u64_words = ((vocab_size as usize) + 63) / 64;

    // Warmup 2 episodes
    for _ in 0..2 {
        matcher.reset().unwrap();
        for &b in sample {
            let _ = matcher.compute_mask_or_eos().unwrap();
            matcher.consume_token(byte_tok[b as usize]).unwrap();
        }
        let _ = matcher.compute_mask_or_eos().unwrap();
    }

    let t0 = Instant::now();
    let mut total_allowed: u64 = 0;
    let mut h: u64 = 0xcbf29ce484222325;
    for _ in 0..reps {
        matcher.reset().unwrap();
        for &b in sample {
            let m = matcher.compute_mask_or_eos().unwrap();
            total_allowed += m.num_set() as u64;
            h = hash_svob_u64(&m, n_u64_words, h);
            matcher.consume_token(byte_tok[b as usize]).unwrap();
        }
        let m_end = matcher.compute_mask_or_eos().unwrap();
        total_allowed += m_end.num_set() as u64;
        h = hash_svob_u64(&m_end, n_u64_words, h);
    }
    let dt = t0.elapsed().as_nanos() as u64;

    println!("{}", total_allowed);
    println!("{}", h);
    println!("{}", dt);
}
