//! Native macOS ARM64 runtime helpers (SP adjustment, print, mmap, threads, pthread jobs).

use super::*;

pub(super) fn sub_sp_large(a: &mut Asm, mut bytes: u32) {
    while bytes > 0 {
        let step = bytes.min(4080);
        a.sub_imm(31, 31, step);
        bytes -= step;
    }
}

pub(super) fn add_sp_large(a: &mut Asm, mut bytes: u32) {
    while bytes > 0 {
        let step = bytes.min(4080);
        a.add_imm(31, 31, step);
        bytes -= step;
    }
}

pub(super) fn emit_print_u64(a: &mut Asm, lbl: Label) {
    let loop_lbl = a.new_label("ssa_print_u64_loop");
    a.bind(lbl);
    a.stp_pre(29, 30, 31, -48);
    a.mov_sp(29, 31);
    a.mov_sp(1, 31);
    a.add_imm(1, 1, 47);
    a.mov_imm64(2, b'\n' as u64);
    a.strb_imm(2, 1, 0);
    a.mov_imm64(3, 1);
    a.mov_imm64(4, 10);
    a.bind(loop_lbl);
    a.udiv(5, 0, 4);
    a.msub(6, 5, 4, 0);
    a.add_imm(6, 6, b'0' as u32);
    a.sub_imm(1, 1, 1);
    a.strb_imm(6, 1, 0);
    a.add_imm(3, 3, 1);
    a.mov_reg(0, 5);
    a.cbnz(0, loop_lbl);
    a.mov_imm64(0, 1);
    a.mov_reg(2, 3);
    a.bl_import("_write");
    a.ldp_post(29, 30, 31, 48);
    a.ret();
}

/// `__flint_ssa_print_f64(d0 = val)`:
/// Formats `d0` with `_snprintf(buf, 64, "%.6f\n", d0)` using Darwin ARM64 varargs ABI
/// (variadic `double` passed on the stack at `[sp, #0]`) and writes it to fd 1.
pub(super) fn emit_print_f64(a: &mut Asm, lbl: Label) {
    let fmt_off = a.add_rodata(b"%.6f\n\0");
    let done_lbl = a.new_label("ssa_print_f64_done");

    // Frame (96 bytes, 16-byte aligned):
    //   [sp + 0 .. 16):  variadic arg area (`[sp, #0]` = double val)
    //   [sp + 16 .. 80): 64-byte output buffer
    //   [sp + 80 .. 96): saved (x29, x30)
    a.bind(lbl);
    a.sub_imm(31, 31, 96);
    a.stp_off(29, 30, 31, 80);
    a.add_imm(29, 31, 80);

    a.str_d_imm(0, 31, 0);
    a.add_imm(0, 31, 16);
    a.mov_imm64(1, 64);
    a.load_rodata_addr(2, fmt_off);
    a.bl_import("_snprintf");

    // Guard against <= 0 or truncation (>= 64)
    a.mov_w32(2, 0);
    a.cbz(2, done_lbl);
    a.tbnz(2, 31, done_lbl);
    a.mov_imm64(3, 63);
    a.cmp_reg(2, 3);
    a.csel(2, 3, 2, Cond::Hi);

    a.mov_imm64(0, 1);
    a.add_imm(1, 31, 16);
    a.bl_import("_write");

    a.bind(done_lbl);
    a.ldp_off(29, 30, 31, 80);
    a.add_imm(31, 31, 96);
    a.ret();
}

/// `__flint_ssa_print_str(x0 = ptr, x1 = len)`: write `[ptr..ptr+len]` to stdout (fd 1) via `_write`.
pub(super) fn emit_print_str(a: &mut Asm, lbl: Label) {
    let done_lbl = a.new_label("ssa_print_str_done");
    a.bind(lbl);
    a.cbz(1, done_lbl);
    a.stp_pre(29, 30, 31, -16);
    a.mov_sp(29, 31);
    a.mov_reg(2, 1);
    a.mov_reg(1, 0);
    a.mov_imm64(0, 1);
    a.bl_import("_write");
    a.ldp_post(29, 30, 31, 16);
    a.bind(done_lbl);
    a.ret();
}

/// Default stack size (16 MiB) for spawned pthread workers.
/// Multiple of Darwin's 16 KiB page size and well above `PTHREAD_STACK_MIN` (16 KiB),
/// avoiding macOS's tiny 512 KiB default secondary-thread stack on deep recursion.
const WORKER_STACK_BYTES: u64 = 16 * 1024 * 1024;

/// `__flint_ssa_spawn_thread(x0 = fn_ptr, x1 = env_ptr) -> x0 = pthread_t`:
/// Initializes a 16 MiB `pthread_attr_t`, calls `_pthread_create(&tid, &attr, fn_ptr, env_ptr)`,
/// destroys `attr`, and returns `tid`.
pub(super) fn emit_spawn_thread(a: &mut Asm, lbl: Label) {
    // Frame (112 bytes, 16-byte aligned):
    //   [sp +  0 ..  16): saved (x29, x30)
    //   [sp + 16 ..  32): saved (x19, x20)
    //   [sp + 32 ..  48): pthread_t tid at [sp + 32]
    //   [sp + 48 .. 112): pthread_attr_t attr (sizeof == 64 on Darwin ARM64)
    a.bind(lbl);
    a.stp_pre(29, 30, 31, -112);
    a.mov_sp(29, 31);
    a.stp_off(19, 20, 31, 16);

    a.mov_reg(19, 0); // start_routine (fn_ptr)
    a.mov_reg(20, 1); // arg (env_ptr)
    a.mov_imm64(9, 0);
    a.str_u64(9, 31, 32); // tid = 0 fallback if _pthread_create fails

    // _pthread_attr_init(&attr)
    a.add_imm(0, 31, 48);
    a.bl_import("_pthread_attr_init");

    // _pthread_attr_setstacksize(&attr, 16 MiB)
    a.add_imm(0, 31, 48);
    a.mov_imm64(1, WORKER_STACK_BYTES);
    a.bl_import("_pthread_attr_setstacksize");

    // _pthread_create(&tid, &attr, fn_ptr, env_ptr)
    a.add_imm(0, 31, 32); // &tid
    a.add_imm(1, 31, 48); // &attr
    a.mov_reg(2, 19);     // start_routine
    a.mov_reg(3, 20);     // arg
    a.bl_import("_pthread_create");

    // _pthread_attr_destroy(&attr)
    a.add_imm(0, 31, 48);
    a.bl_import("_pthread_attr_destroy");

    a.ldr_u64(0, 31, 32);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_post(29, 30, 31, 112);
    a.ret();
}

/// `__flint_ssa_mmap_file(x0 = path_cstr, x1 = out_pair_ptr)`:
/// opens `path_cstr`, `lseek(fd, 0, SEEK_END)`, `mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0)`,
/// closes `fd`, and writes `[ptr, len]` to `out_pair_ptr`.
pub(super) fn emit_mmap_file(a: &mut Asm, lbl: Label) {
    let fail_lbl = a.new_label("ssa_mmap_fail");
    let empty_lbl = a.new_label("ssa_mmap_empty");
    let done_lbl = a.new_label("ssa_mmap_done");

    a.bind(lbl);
    a.stp_pre(29, 30, 31, -48);
    a.mov_sp(29, 31);
    a.stp_off(19, 20, 31, 16);
    a.stp_off(21, 22, 31, 32);

    a.mov_reg(19, 1); // x19 = out_pair_ptr
    a.mov_imm64(1, 0); // O_RDONLY
    a.bl_import("_open");
    a.mov_reg(20, 0); // x20 = fd
    // Check negative fd (bit 31 set -> unsigned > 0x7FFFFFFF)
    a.mov_imm64(9, 0x7FFF_FFFF);
    a.cmp_reg(20, 9);
    a.b_cond(Cond::Hi, fail_lbl);

    // len = lseek(fd, 0, SEEK_END=2)
    a.mov_reg(0, 20);
    a.mov_imm64(1, 0);
    a.mov_imm64(2, 2);
    a.bl_import("_lseek");
    a.mov_reg(21, 0); // x21 = len
    a.cbz(21, empty_lbl);

    // ptr = mmap(NULL, len, PROT_READ=1, MAP_PRIVATE=2, fd, 0)
    a.mov_imm64(0, 0);
    a.mov_reg(1, 21);
    a.mov_imm64(2, 1);
    a.mov_imm64(3, 2);
    a.mov_reg(4, 20);
    a.mov_imm64(5, 0);
    a.bl_import("_mmap");
    a.mov_reg(22, 0); // x22 = ptr

    a.mov_reg(0, 20);
    a.bl_import("_close");

    a.str_u64(22, 19, 0);
    a.str_u64(21, 19, 8);
    a.b(done_lbl);

    a.bind(empty_lbl);
    a.mov_reg(0, 20);
    a.bl_import("_close");

    a.bind(fail_lbl);
    a.mov_imm64(9, 0);
    a.str_u64(9, 19, 0);
    a.str_u64(9, 19, 8);

    a.bind(done_lbl);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_post(29, 30, 31, 48);
    a.ret();
}

/// `__flint_ssa_parse_threads(x0 = argv, x1 = argc) -> x0 = threads in 1..=64`
pub(super) fn emit_parse_threads(a: &mut Asm, lbl: Label) {
    let parse_loop = a.new_label("ssa_parse_thr_loop");
    let parse_done = a.new_label("ssa_parse_thr_done");
    let default_one = a.new_label("ssa_parse_thr_def1");
    let clamp_hi = a.new_label("ssa_parse_thr_hi");

    a.bind(lbl);
    a.cmp_imm(1, 3);
    a.b_cond(Cond::Lo, default_one);
    a.ldr_u64(2, 0, 16); // x2 = argv[2]
    a.cbz(2, default_one);
    a.mov_imm64(0, 0); // acc = 0
    a.mov_imm64(4, 10);
    a.bind(parse_loop);
    a.ldrb_imm(3, 2, 0);
    a.cbz(3, parse_done);
    a.sub_imm(3, 3, b'0' as u32);
    a.cmp_imm(3, 10);
    a.b_cond(Cond::Hs, parse_done);
    a.mul(0, 0, 4);
    a.add_reg(0, 0, 3);
    a.add_imm(2, 2, 1);
    a.b(parse_loop);

    a.bind(parse_done);
    a.cbnz(0, clamp_hi);
    a.bind(default_one);
    a.mov_imm64(0, 1);
    a.ret();

    a.bind(clamp_hi);
    a.mov_imm64(5, 64);
    a.cmp_reg(0, 5);
    a.csel(0, 5, 0, Cond::Hi);
    a.ret();
}

/// `__flint_run_jobs_<callee>(x0 = jobs_ptr, x1 = count)`:
/// Each job is 32 bytes `[arg0, arg1, arg2, out_ptr]`.
/// Runs job 0 on the main thread and jobs `1..count` on pthreads invoking the ACTUAL SSA-compiled `callee`.
pub(super) fn emit_run_slice_jobs(a: &mut Asm, runner_lbl: Label, tramp_lbl: Label, callee_lbl: Label) {
    // 1. Pthread trampoline: x0 = job_ptr -> calls `callee(job[0], job[1], job[2])`, stores x0 to *job[3]
    a.bind(tramp_lbl);
    a.stp_pre(29, 30, 31, -32);
    a.mov_sp(29, 31);
    a.str_u64(19, 31, 16);
    a.mov_reg(19, 0); // x19 = job_ptr
    a.ldr_u64(0, 19, 0);
    a.ldr_u64(1, 19, 8);
    a.ldr_u64(2, 19, 16);
    a.bl(callee_lbl);
    a.ldr_u64(9, 19, 24); // x9 = out_ptr
    a.str_u64(0, 9, 0);
    a.mov_imm64(0, 0);
    a.ldr_u64(19, 31, 16);
    a.ldp_post(29, 30, 31, 32);
    a.ret();

    // 2. Runner: x0 = jobs_ptr, x1 = count (dynamically allocates tids[count] on heap — no 64-thread cap!)
    let early_ret = a.new_label("run_jobs_early_ret");
    let done_lbl = a.new_label("run_jobs_done");
    let spawn_loop = a.new_label("run_jobs_spawn_loop");
    let spawn_attr_destroy = a.new_label("run_jobs_attr_destroy");
    let spawn_done = a.new_label("run_jobs_spawn_done");
    let join_loop = a.new_label("run_jobs_join_loop");
    let skip_free = a.new_label("run_jobs_skip_free");

    a.bind(runner_lbl);
    a.cbz(1, early_ret);
    // Frame (128 bytes, 16-byte aligned):
    //   [sp +  0 ..  16): saved (x29, x30)
    //   [sp + 16 ..  64): saved (x19..x24)
    //   [sp + 64 .. 128): pthread_attr_t attr (sizeof == 64 on Darwin ARM64)
    a.stp_pre(29, 30, 31, -128);
    a.mov_sp(29, 31);
    a.stp_off(19, 20, 31, 16);
    a.stp_off(21, 22, 31, 32);
    a.stp_off(23, 24, 31, 48);

    a.mov_reg(19, 0); // x19 = jobs_ptr
    a.mov_reg(20, 1); // x20 = count
    a.mov_imm64(22, 0); // x22 = tids_ptr = NULL

    // If count > 1, allocate tids = malloc(count * 8) and configure 16 MiB pthread_attr_t
    a.mov_imm64(9, 1);
    a.cmp_reg(20, 9);
    a.b_cond(Cond::Ls, spawn_done);
    a.lsl_imm(0, 20, 3);
    a.bl_import("_malloc");
    a.mov_reg(22, 0); // x22 = tids_ptr

    a.add_imm(0, 31, 64);
    a.bl_import("_pthread_attr_init");
    a.add_imm(0, 31, 64);
    a.mov_imm64(1, WORKER_STACK_BYTES);
    a.bl_import("_pthread_attr_setstacksize");

    a.mov_imm64(21, 1); // x21 = t = 1

    // Spawn threads for t = 1..count
    a.bind(spawn_loop);
    a.cmp_reg(21, 20);
    a.b_cond(Cond::Hs, spawn_attr_destroy);
    // x0 = &tids[t] = x22 + t * 8
    a.lsl_imm(9, 21, 3);
    a.add_reg(0, 22, 9);
    a.add_imm(1, 31, 64); // &attr (16 MiB stack)
    a.load_label_addr(2, tramp_lbl);
    // x3 = &jobs[t] = jobs_ptr + t * 32
    a.lsl_imm(10, 21, 5);
    a.add_reg(3, 19, 10);
    a.bl_import("_pthread_create");
    a.add_imm(21, 21, 1);
    a.b(spawn_loop);

    a.bind(spawn_attr_destroy);
    a.add_imm(0, 31, 64);
    a.bl_import("_pthread_attr_destroy");

    a.bind(spawn_done);
    // Execute job 0 directly on main thread
    a.ldr_u64(0, 19, 0);
    a.ldr_u64(1, 19, 8);
    a.ldr_u64(2, 19, 16);
    a.bl(callee_lbl);
    a.ldr_u64(9, 19, 24);
    a.str_u64(0, 9, 0);

    // Join threads t = 1..count and free tids_ptr
    a.cbz(22, skip_free);
    a.mov_imm64(21, 1);
    a.bind(join_loop);
    a.cmp_reg(21, 20);
    a.b_cond(Cond::Hs, done_lbl);
    a.lsl_imm(10, 21, 3);
    a.add_reg(9, 22, 10);
    a.ldr_u64(0, 9, 0);
    a.mov_imm64(1, 0);
    a.bl_import("_pthread_join");
    a.add_imm(21, 21, 1);
    a.b(join_loop);

    a.bind(done_lbl);
    a.mov_reg(0, 22);
    a.bl_import("_free");

    a.bind(skip_free);
    a.ldp_off(23, 24, 31, 48);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_post(29, 30, 31, 128);
    a.bind(early_ret);
    a.ret();
}

