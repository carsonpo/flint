use safetensors::{Dtype, SafeTensors};
use std::ffi::CString;
use std::os::raw::{c_int, c_void};
use std::time::Instant;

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
fn dtype_code(dt: Dtype) -> u64 {
    match dt {
        Dtype::BOOL => 1,
        Dtype::U8 => 2,
        Dtype::I8 => 3,
        Dtype::F8_E5M2 => 4,
        Dtype::F8_E4M3 => 5,
        Dtype::I16 => 6,
        Dtype::U16 => 7,
        Dtype::F16 => 8,
        Dtype::BF16 => 9,
        Dtype::I32 => 10,
        Dtype::U32 => 11,
        Dtype::F32 => 12,
        Dtype::I64 => 13,
        Dtype::U64 => 14,
        Dtype::F64 => 15,
        _ => 0,
    }
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let data = mmap_file(&path);
    let hdr_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    let payload_base = data.as_ptr() as usize + 8 + hdr_len;

    // Auto-detect real HF BERT/BGE checkpoint vs synthetic LLaMA checkpoint
    let st_w = SafeTensors::deserialize(data).unwrap();
    let keys: [&str; 5] = if st_w.tensor("embeddings.word_embeddings.weight").is_ok() {
        [
            "embeddings.word_embeddings.weight",
            "encoder.layer.0.attention.self.query.weight",
            "encoder.layer.5.intermediate.dense.weight",
            "encoder.layer.11.output.dense.weight",
            "pooler.dense.weight",
        ]
    } else {
        [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.15.mlp.gate_proj.weight",
            "model.layers.31.self_attn.v_proj.weight",
            "model.layers.47.mlp.down_proj.weight",
            "model.layers.63.input_layernorm.weight",
        ]
    };

    let t0 = Instant::now();
    let mut checksum: u64 = 0;
    for _ in 0..200 {
        let st = SafeTensors::deserialize(data).unwrap();
        checksum += st.len() as u64;
        for _ in 0..100 {
            let t0v = st.tensor(keys[0]).unwrap();
            let t1v = st.tensor(keys[1]).unwrap();
            let t2v = st.tensor(keys[2]).unwrap();
            let t3v = st.tensor(keys[3]).unwrap();
            let t4v = st.tensor(keys[4]).unwrap();

            let i0_end = (t0v.data().as_ptr() as usize - payload_base + t0v.data().len()) as u64;
            let i1_start = (t1v.data().as_ptr() as usize - payload_base) as u64;
            let i2_dt = dtype_code(t2v.dtype());
            let i3_dim0 = t3v.shape()[0] as u64;
            let i4_ndim = t4v.shape().len() as u64;
            checksum += i0_end + i1_start + i2_dt + i3_dim0 + i4_ndim;
        }
    }
    let dt = t0.elapsed().as_nanos() as u64;

    println!("{}", checksum);
    println!("{}", dt);
}
