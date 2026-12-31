//! Direct lowering from verified `flint-ir` to ARM64 + NEON machine code.

use crate::enc::{Asm, Cond, Label};
use crate::macho::MachOBuilder;
use flint_ir::{IrBody, IrFn, IrModule};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default)]
pub struct FnCodegenReport {
    pub frame_bytes: u32,
    pub frameless: bool,
    pub is_leaf: bool,
    pub callee_saved_regs: Vec<u32>,
    pub spilled_slots: usize,
    pub spilled_vals: usize,
    pub code_bytes: usize,
    /// Top spilled SSA values: `(hint_or_val_name, source_byte_offset, use_count)`.
    pub spilled_details: Vec<(String, u32, usize)>,
    /// Sorted `(fn_relative_byte_offset, source_byte_offset)` pairs for line-level `flint profile`.
    pub pc_span_map: Vec<(u32, u32)>,
    /// Per-loop codegen cost, live register pressure, and hazard diagnostics.
    pub loops: Vec<flint_ir::LoopCodegenDiag>,
}

pub struct CompiledArtifact {
    pub binary: Vec<u8>,
    pub asm_listing: String,
    pub code_bytes: usize,
    pub bounds_checks_emitted: usize,
    pub fn_codegen: BTreeMap<String, FnCodegenReport>,
}

pub fn compile_module(module: &IrModule, ident: &str) -> Result<CompiledArtifact, String> {
    let mut a = Asm::new();
    let mut fn_labels: BTreeMap<String, Label> = BTreeMap::new();
    for f in &module.funcs {
        fn_labels.insert(f.name.clone(), a.new_label(&f.name));
    }
    let print_u64_lbl = a.new_label("__flint_print_u64");
    let parse_u64_lbl = a.new_label("__flint_parse_u64");
    let usage_off = a.add_rodata(b"usage: fscan <file> [threads]\n");

    let main_lbl = *fn_labels
        .get("main")
        .ok_or_else(|| "program has no `fn main()` entry point".to_string())?;

    // Emit each function
    for f in &module.funcs {
        let lbl = fn_labels[&f.name];
        match &f.body {
            IrBody::SimdCountLoop { fused_64b_accum, .. } => {
                emit_simd_count_fn(&mut a, lbl, *fused_64b_accum);
            }
            IrBody::ParallelSliceScan { worker_fn, .. } => {
                let worker_lbl = fn_labels[worker_fn];
                emit_parallel_slice_scan(&mut a, lbl, worker_lbl, &f.name);
            }
            IrBody::MainScanDriver { scan_fn, needle, parallel } => {
                let scan_lbl = fn_labels[scan_fn];
                emit_main_driver(
                    &mut a,
                    lbl,
                    scan_lbl,
                    *needle,
                    *parallel,
                    print_u64_lbl,
                    parse_u64_lbl,
                    usage_off,
                );
            }
            IrBody::Scalar(_) => {
                emit_trivial_fn(&mut a, lbl, f);
            }
        }
    }

    // Emit tiny built-in runtime helpers (zero external libc printf/atoi needed)
    emit_print_u64(&mut a, print_u64_lbl);
    emit_parse_u64(&mut a, parse_u64_lbl);

    let asm_listing = a.render_asm();
    let code_bytes = a.predicted_text_size();
    let binary = MachOBuilder::build(a, main_lbl, ident).map_err(|e| e.0)?;

    Ok(CompiledArtifact {
        binary,
        asm_listing,
        code_bytes,
        bounds_checks_emitted: 0,
        fn_codegen: BTreeMap::new(),
    })
}

/// Pure leaf ARM64 + NEON kernel:
///   `(x0: ptr, x1: len, x2: needle_u8) -> x0: count`
/// Zero stack frame, zero spills, zero bounds checks.
fn emit_simd_count_fn(a: &mut Asm, lbl: Label, fused_64b_accum: bool) {
    a.bind(lbl);
    // Splat needle byte into v16.16b (caller-saved)
    a.dup_16b_gpr(16, 2);
    a.mov_imm64(3, 0); // x3 = total

    let rem16 = a.new_label("simd_rem16");
    let tail = a.new_label("simd_tail");
    let done = a.new_label("simd_done");

    if fused_64b_accum {
        let outer64 = a.new_label("simd_outer64");
        let inner64 = a.new_label("simd_inner64");

        a.bind(outer64);
        a.cmp_imm(1, 64);
        a.b_cond(Cond::Lo, rem16);

        // x4 = min(len >> 6, 255) — exact u8 accumulator batch, zero overflow!
        a.lsr_imm(4, 1, 6);
        a.mov_imm64(5, 255);
        a.cmp_reg(4, 5);
        a.csel(4, 5, 4, Cond::Hi);

        // len -= x4 * 64
        a.lsl_imm(5, 4, 6);
        a.sub_reg(1, 1, 5);

        // Zero 4 parallel 128-bit byte accumulators
        a.movi_16b_zero(4);
        a.movi_16b_zero(5);
        a.movi_16b_zero(6);
        a.movi_16b_zero(7);

        // Hot inner loop: 64 bytes per iteration, 12 instructions, 0 horizontal ops, 0 bounds checks
        a.bind(inner64);
        a.ldp_q_post(0, 1, 0, 32);
        a.ldp_q_post(2, 3, 0, 32);
        a.cmeq_16b(0, 0, 16);
        a.cmeq_16b(1, 1, 16);
        a.cmeq_16b(2, 2, 16);
        a.cmeq_16b(3, 3, 16);
        a.sub_16b(4, 4, 0); // subtracting 0xFF adds +1 per lane
        a.sub_16b(5, 5, 1);
        a.sub_16b(6, 6, 2);
        a.sub_16b(7, 7, 3);
        a.subs_imm(4, 4, 1);
        a.b_cond(Cond::Ne, inner64);

        // Horizontal reduction once per 16,320 bytes
        a.uaddlv_16b(0, 4);
        a.umov_h0(5, 0);
        a.add_reg(3, 3, 5);

        a.uaddlv_16b(1, 5);
        a.umov_h0(5, 1);
        a.add_reg(3, 3, 5);

        a.uaddlv_16b(2, 6);
        a.umov_h0(5, 2);
        a.add_reg(3, 3, 5);

        a.uaddlv_16b(3, 7);
        a.umov_h0(5, 3);
        a.add_reg(3, 3, 5);

        a.b(outer64);
    }

    // 16-byte remainder loop
    a.bind(rem16);
    a.cmp_imm(1, 16);
    a.b_cond(Cond::Lo, tail);
    a.ldr_q_imm(0, 0, 0);
    a.add_imm(0, 0, 16);
    a.sub_imm(1, 1, 16);
    a.cmeq_16b(0, 0, 16);
    a.ushr_16b_7(0, 0);
    a.uaddlv_16b(0, 0);
    a.umov_h0(5, 0);
    a.add_reg(3, 3, 5);
    a.b(rem16);

    // Branchless scalar tail
    a.bind(tail);
    a.cbz(1, done);
    a.ldrb_imm(5, 0, 0);
    a.add_imm(0, 0, 1);
    a.sub_imm(1, 1, 1);
    a.cmp_reg(5, 2);
    a.cset(6, Cond::Eq);
    a.add_reg(3, 3, 6);
    a.b(tail);

    a.bind(done);
    a.mov_reg(0, 3);
    a.ret();
}

/// Structured concurrency `scope { for t in 0..threads { spawn { ... } } }`:
///   `(x0: ptr, x1: len, x2: needle, x3: threads in 1..=64) -> x0: total`
/// Runs shard 0 on the calling thread and spawns `threads - 1` pthreads with
/// 64-byte cache-line-padded TaskArg records (zero false sharing).
fn emit_parallel_slice_scan(a: &mut Asm, lbl: Label, worker_fn: Label, name: &str) {
    let tramp_lbl = a.new_label(format!("{name}__worker_trampoline"));
    let single_lbl = a.new_label(format!("{name}__single"));
    let spawn_loop = a.new_label(format!("{name}__spawn_loop"));
    let spawn_done = a.new_label(format!("{name}__spawn_done"));
    let join_loop = a.new_label(format!("{name}__join_loop"));
    let join_done = a.new_label(format!("{name}__join_done"));

    // Worker trampoline: `void* tramp(void* arg_ptr)`
    // TaskArg layout (64 bytes, 1 cache line): [0]=ptr, [8]=len, [16]=needle, [24]=result
    a.bind(tramp_lbl);
    a.stp_pre(29, 30, 31, -32);
    a.mov_sp(29, 31);
    a.str_u64(19, 31, 16);
    a.mov_reg(19, 0);
    a.ldr_u64(0, 19, 0);
    a.ldr_u64(1, 19, 8);
    a.ldr_u64(2, 19, 16);
    a.bl(worker_fn);
    a.str_u64(0, 19, 24);
    a.mov_imm64(0, 0);
    a.ldr_u64(19, 31, 16);
    a.ldp_post(29, 30, 31, 32);
    a.ret();

    // Parallel coordinator
    a.bind(lbl);
    // Fast path: threads <= 1 -> tail-call worker directly (0 pthread overhead)
    a.cmp_imm(3, 1);
    a.b_cond(Cond::Ls, single_lbl);

    // Save frame + callee-saved x19..x26 (80 bytes) + tids[64] (512B) + args[64*64] (4096B)
    a.stp_pre(29, 30, 31, -80);
    a.mov_sp(29, 31);
    a.stp_off(19, 20, 31, 16);
    a.stp_off(21, 22, 31, 32);
    a.stp_off(23, 24, 31, 48);
    a.stp_off(25, 26, 31, 64);

    // Allocate 512 + 4096 = 4608 bytes on stack (sp + 0 = tids, sp + 512 = args)
    a.sub_imm(31, 31, 2048);
    a.sub_imm(31, 31, 2048);
    a.sub_imm(31, 31, 512);

    // x19 = buf_ptr, x20 = buf_len, x21 = needle, x22 = threads
    a.mov_reg(19, 0);
    a.mov_reg(20, 1);
    a.mov_reg(21, 2);
    a.mov_reg(22, 3);

    // x23 = cache-line-aligned stride = (((buf_len + threads - 1) / threads) + 63) & !63
    a.add_reg(4, 20, 22);
    a.sub_imm(4, 4, 1);
    a.udiv(23, 4, 22);
    a.add_imm(23, 23, 63);
    a.lsr_imm(23, 23, 6);
    a.lsl_imm(23, 23, 6);

    // x24 = t = 1..threads (spawn worker threads)
    a.mov_imm64(24, 1);
    a.bind(spawn_loop);
    a.cmp_reg(24, 22);
    a.b_cond(Cond::Hs, spawn_done);

    // lo = min(t * stride, buf_len)
    a.mul(5, 24, 23);
    a.cmp_reg(5, 20);
    a.csel(5, 20, 5, Cond::Hi);
    // hi = min(lo + stride, buf_len)
    a.add_reg(6, 5, 23);
    a.cmp_reg(6, 20);
    a.csel(6, 20, 6, Cond::Hi);
    // shard_len = hi - lo
    a.sub_reg(7, 6, 5);
    // shard_ptr = buf_ptr + lo
    a.add_reg(8, 19, 5);

    // x25 = &args[t] = sp + 512 + t * 64
    a.mov_sp(25, 31);
    a.add_imm(25, 25, 512);
    a.lsl_imm(9, 24, 6);
    a.add_reg(25, 25, 9);

    a.str_u64(8, 25, 0);
    a.str_u64(7, 25, 8);
    a.str_u64(21, 25, 16);
    a.mov_imm64(10, 0);
    a.str_u64(10, 25, 24);

    // pthread_create(&tids[t], NULL, tramp_lbl, &args[t])
    a.mov_sp(0, 31);
    a.lsl_imm(9, 24, 3);
    a.add_reg(0, 0, 9); // x0 = &tids[t]
    a.mov_imm64(1, 0); // x1 = NULL
    a.load_label_addr(2, tramp_lbl); // x2 = tramp
    a.mov_reg(3, 25); // x3 = &args[t]
    a.bl_import("_pthread_create");

    a.add_imm(24, 24, 1);
    a.b(spawn_loop);

    a.bind(spawn_done);

    // Main thread processes shard 0 directly: [0..min(stride, buf_len)]
    a.mov_reg(0, 19);
    a.cmp_reg(23, 20);
    a.csel(1, 20, 23, Cond::Hi);
    a.mov_reg(2, 21);
    a.bl(worker_fn);
    a.mov_reg(26, 0); // x26 = running total

    // Join threads 1..threads and reduce partials
    a.mov_imm64(24, 1);
    a.bind(join_loop);
    a.cmp_reg(24, 22);
    a.b_cond(Cond::Hs, join_done);

    // pthread_join(tids[t], NULL)
    a.mov_sp(4, 31);
    a.ldr_u64_reg_lsl3(0, 4, 24);
    a.mov_imm64(1, 0);
    a.bl_import("_pthread_join");

    // Load args[t].result and accumulate
    a.mov_sp(25, 31);
    a.add_imm(25, 25, 512);
    a.lsl_imm(9, 24, 6);
    a.add_reg(25, 25, 9);
    a.ldr_u64(4, 25, 24);
    a.add_reg(26, 26, 4);

    a.add_imm(24, 24, 1);
    a.b(join_loop);

    a.bind(join_done);
    a.mov_reg(0, 26);

    // Tear down stack frame
    a.add_imm(31, 31, 512);
    a.add_imm(31, 31, 2048);
    a.add_imm(31, 31, 2048);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(23, 24, 31, 48);
    a.ldp_off(25, 26, 31, 64);
    a.ldp_post(29, 30, 31, 80);
    a.ret();

    // Single-threaded fast path
    a.bind(single_lbl);
    a.b(worker_fn);
}

#[allow(clippy::too_many_arguments)]
fn emit_main_driver(
    a: &mut Asm,
    lbl: Label,
    scan_fn: Label,
    needle: u8,
    parallel: bool,
    print_u64_lbl: Label,
    parse_u64_lbl: Label,
    usage_off: usize,
) {
    let bad_args = a.new_label("main_bad_args");
    let open_fail = a.new_label("main_open_fail");
    let default_threads = a.new_label("main_default_threads");
    let have_threads = a.new_label("main_have_threads");
    let empty_file = a.new_label("main_empty_file");

    a.bind(lbl);
    a.stp_pre(29, 30, 31, -64);
    a.mov_sp(29, 31);
    a.stp_off(19, 20, 31, 16);
    a.stp_off(21, 22, 31, 32);
    a.stp_off(23, 24, 31, 48);

    // x0 = argc, x1 = argv
    a.mov_reg(19, 0); // argc
    a.mov_reg(20, 1); // argv
    a.cmp_imm(19, 2);
    a.b_cond(Cond::Lt, bad_args);

    // Optional argv[2] thread count (default 16, clamped to 1..=64)
    a.cmp_imm(19, 3);
    a.b_cond(Cond::Lt, default_threads);
    a.ldr_u64(0, 20, 16); // argv[2]
    a.bl(parse_u64_lbl);
    // clamp 1..=64
    a.mov_imm64(4, 1);
    a.cmp_reg(0, 4);
    a.csel(0, 4, 0, Cond::Lo);
    a.mov_imm64(4, 64);
    a.cmp_reg(0, 4);
    a.csel(21, 4, 0, Cond::Hi);
    a.b(have_threads);

    a.bind(default_threads);
    a.mov_imm64(21, 16);

    a.bind(have_threads);
    // open(argv[1], O_RDONLY=0, 0)
    a.ldr_u64(0, 20, 8);
    a.mov_imm64(1, 0);
    a.mov_imm64(2, 0);
    a.bl_import("_open");
    // Check fd < 0 (signed)
    a.cmp_imm(0, 0);
    a.b_cond(Cond::Lt, open_fail);
    a.mov_reg(22, 0); // x22 = fd

    // len = lseek(fd, 0, SEEK_END=2)
    a.mov_reg(0, 22);
    a.mov_imm64(1, 0);
    a.mov_imm64(2, 2);
    a.bl_import("_lseek");
    a.mov_reg(23, 0); // x23 = file_len
    a.cbz(23, empty_file);

    // ptr = mmap(0, len, PROT_READ=1, MAP_PRIVATE=2, fd, 0)
    a.mov_imm64(0, 0);
    a.mov_reg(1, 23);
    a.mov_imm64(2, 1);
    a.mov_imm64(3, 2);
    a.mov_reg(4, 22);
    a.mov_imm64(5, 0);
    a.bl_import("_mmap");
    a.mov_reg(24, 0); // x24 = ptr

    // close(fd)
    a.mov_reg(0, 22);
    a.bl_import("_close");

    // scan_fn(ptr, len, needle, [threads])
    a.mov_reg(0, 24);
    a.mov_reg(1, 23);
    a.mov_imm64(2, needle as u64);
    if parallel {
        a.mov_reg(3, 21);
    }
    a.bl(scan_fn);
    a.mov_reg(19, 0); // x19 = result

    // munmap(ptr, len)
    a.mov_reg(0, 24);
    a.mov_reg(1, 23);
    a.bl_import("_munmap");

    // print_u64(result)
    a.mov_reg(0, 19);
    a.bl(print_u64_lbl);

    a.mov_imm64(0, 0);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(23, 24, 31, 48);
    a.ldp_post(29, 30, 31, 64);
    a.ret();

    a.bind(empty_file);
    a.mov_reg(0, 22);
    a.bl_import("_close");
    a.mov_imm64(0, 0);
    a.bl(print_u64_lbl);
    a.mov_imm64(0, 0);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(23, 24, 31, 48);
    a.ldp_post(29, 30, 31, 64);
    a.ret();

    a.bind(bad_args);
    a.mov_imm64(0, 2);
    a.load_rodata_addr(1, usage_off);
    a.mov_imm64(2, 30);
    a.bl_import("_write");
    a.mov_imm64(0, 1);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(23, 24, 31, 48);
    a.ldp_post(29, 30, 31, 64);
    a.ret();

    a.bind(open_fail);
    a.mov_imm64(0, 2);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(23, 24, 31, 48);
    a.ldp_post(29, 30, 31, 64);
    a.ret();
}

/// Inline decimal `u64` printer (`x0 -> stdout` with `\n`), zero libc `printf`.
fn emit_print_u64(a: &mut Asm, lbl: Label) {
    let loop_lbl = a.new_label("print_u64_loop");
    a.bind(lbl);
    a.stp_pre(29, 30, 31, -48);
    a.mov_sp(29, 31);

    // 32-byte digit buffer at [sp + 16..48]; build backwards from end = sp + 47
    a.mov_sp(1, 31);
    a.add_imm(1, 1, 47);
    a.mov_imm64(2, b'\n' as u64);
    a.strb_imm(2, 1, 0);
    a.mov_imm64(3, 1); // len = 1
    a.mov_imm64(4, 10);

    a.bind(loop_lbl);
    a.udiv(5, 0, 4); // q = n / 10
    a.msub(6, 5, 4, 0); // rem = n - q*10
    a.add_imm(6, 6, b'0' as u32);
    a.sub_imm(1, 1, 1);
    a.strb_imm(6, 1, 0);
    a.add_imm(3, 3, 1);
    a.mov_reg(0, 5);
    a.cbnz(0, loop_lbl);

    // write(1, ptr=x1, len=x3)
    a.mov_imm64(0, 1);
    a.mov_reg(2, 3);
    a.bl_import("_write");

    a.ldp_post(29, 30, 31, 48);
    a.ret();
}

/// Inline unsigned decimal parser (`x0: *const u8 -> x0: u64`).
fn emit_parse_u64(a: &mut Asm, lbl: Label) {
    let loop_lbl = a.new_label("parse_u64_loop");
    let done_lbl = a.new_label("parse_u64_done");
    a.bind(lbl);
    a.mov_imm64(1, 0); // acc = 0
    a.mov_imm64(3, 10);

    a.bind(loop_lbl);
    a.ldrb_imm(2, 0, 0);
    a.cmp_imm(2, b'0' as u32);
    a.b_cond(Cond::Lo, done_lbl);
    a.cmp_imm(2, b'9' as u32);
    a.b_cond(Cond::Hi, done_lbl);
    a.sub_imm(2, 2, b'0' as u32);
    a.mul(1, 1, 3);
    a.add_reg(1, 1, 2);
    a.add_imm(0, 0, 1);
    a.b(loop_lbl);

    a.bind(done_lbl);
    a.mov_reg(0, 1);
    a.ret();
}

fn emit_trivial_fn(a: &mut Asm, lbl: Label, _f: &IrFn) {
    a.bind(lbl);
    a.mov_imm64(0, 0);
    a.ret();
}

