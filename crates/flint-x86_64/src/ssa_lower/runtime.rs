//! Native Linux x86-64 runtime helpers (CPUID, clock, print, mmap, threads, pthread jobs).

use super::*;


/// `__flint_x64_cpu_features() -> rax`:
///   bit 0: AVX2 + FMA3 + OS YMM state (`XCR0[2:1] == 0b11`)
///   bit 1: AVX-512F + AVX-512BW + AVX-512VL + OS ZMM/opmask state (`XCR0[7:5] == 0b111`)
pub(super) fn emit_cpu_features(a: &mut X64Asm, lbl: Label) {
    let done_lbl = a.new_label("x64_cpuid_done");
    let check_avx512_lbl = a.new_label("x64_cpuid_check_512");
    a.bind(lbl);
    a.push(RBX);
    a.xor_reg(R8, R8);

    // Leaf 1: check OSXSAVE (ECX[27]) and capture FMA3 (ECX[12]) in R9
    a.mov_imm64(RAX, 1);
    a.xor_reg(RCX, RCX);
    a.cpuid();
    a.mov_reg(R9, RCX);
    a.mov_imm64(R11, 1 << 27);
    a.test_reg(RCX, R11);
    a.jcc(Cc::E, done_lbl);

    // XGETBV(0): capture XCR0 in R10, require XMM+YMM state (0x6)
    a.xor_reg(RCX, RCX);
    a.xgetbv();
    a.mov_reg(R10, RAX);
    a.mov_reg(R11, R10);
    a.and_imm32(R11, 0x06);
    a.cmp_imm32(R11, 0x06);
    a.jcc(Cc::Ne, done_lbl);

    // Leaf 7, subleaf 0: EBX has AVX2 (bit 5), AVX-512F (16), AVX-512BW (30), AVX-512VL (31)
    a.mov_imm64(RAX, 7);
    a.xor_reg(RCX, RCX);
    a.cpuid();

    // Check AVX2 (EBX[5]) + FMA3 (R9[12])
    a.mov_imm64(R11, 1 << 5);
    a.test_reg(RBX, R11);
    a.jcc(Cc::E, check_avx512_lbl);
    a.mov_imm64(R11, 1 << 12);
    a.test_reg(R9, R11);
    a.jcc(Cc::E, check_avx512_lbl);
    a.or_imm32(R8, 1);

    // Check AVX-512F/BW/VL (EBX & 0xC001_0000 == 0xC001_0000) + OS ZMM state (XCR0 & 0xE6 == 0xE6)
    a.bind(check_avx512_lbl);
    a.mov_reg(R11, R10);
    a.and_imm32(R11, 0xE6);
    a.cmp_imm32(R11, 0xE6);
    a.jcc(Cc::Ne, done_lbl);
    a.mov_imm64(R11, 0xC001_0000);
    a.mov_reg(RAX, RBX);
    a.and_reg(RAX, R11);
    a.cmp_reg(RAX, R11);
    a.jcc(Cc::Ne, done_lbl);
    a.or_imm32(R8, 2);

    a.bind(done_lbl);
    a.mov_reg(RAX, R8);
    a.pop(RBX);
    a.ret();
}

/// The word that says if the CPU has FMA3: 0 is not known yet, 1 is yes, 2 is no.
pub(super) const FMA_FLAG: &str = "__flint_flag_fma";

/// `xmm13 = xmm13 * xmm14 + xmm15` for each lane, rounded one time. Keeps all other registers except
/// the scratch registers, so the register allocator does not see a call.
///
/// `features` gives the label of `cpu_features`. The first call then sets [`FMA_FLAG`].
pub(super) fn emit_fma_slow(a: &mut X64Asm, lbl: Label, lanes: i32, is_f32: bool, features: Option<Label>) {
    const GPRS: [u8; 7] = [RCX, RDX, RSI, RDI, R8, R9, R10];
    // (A C function of Windows may overwrite the 32 bytes above its return address.)
    let (shadow, fma, fmaf) = if a.windows {
        (win_abi::SHADOW, "ucrtbase.dll!fma", "ucrtbase.dll!fmaf")
    } else {
        (0, "fma", "fmaf")
    };
    let xmms = shadow;
    let ops = xmms + 13 * 16;
    let saved = ops + 3 * 16;
    let libm = a.new_label("x64_fma_libm");
    let done = a.new_label("x64_fma_done");
    a.bind(lbl);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.sub_imm32(RSP, saved + 64);
    a.and_imm32(RSP, -16);
    for (i, r) in GPRS.into_iter().enumerate() {
        a.store_mem64(RSP, saved + 8 * i as i32, r);
    }
    for x in 0..16u8 {
        a.movups_m_x(RSP, xmms + 16 * i32::from(x), x);
    }
    if let Some(features) = features {
        let known = a.new_label("x64_fma_known");
        a.cmp_flag_imm8(FMA_FLAG, 0);
        a.jcc(Cc::Ne, known);
        a.call_label(features);
        // Bit 0 says that the CPU has AVX2 and FMA3: 1 if it is set, 2 if not.
        a.and_imm32(RAX, 1);
        a.mov_imm64(RCX, 2);
        a.sub_reg(RCX, RAX);
        a.store_flag(FMA_FLAG, RCX);
        a.bind(known);
        a.cmp_flag_imm8(FMA_FLAG, 1);
        a.jcc(Cc::Ne, libm);
        emit_fma3(a, 13, 14, 15, lanes, is_f32);
        a.movups_m_x(RSP, ops, 15);
        a.jmp(done);
    }
    a.bind(libm);
    let size = if is_f32 { 4 } else { 8 };
    for lane in 0..lanes {
        for op in 0..3u8 {
            let at = ops + 16 * i32::from(op) + size * lane;
            if is_f32 {
                a.movss_x_m(op, RSP, at);
            } else {
                a.movsd_x_m(op, RSP, at);
            }
        }
        if is_f32 {
            a.call_import(fmaf);
            a.movss_m_x(RSP, ops + size * lane, 0);
        } else {
            a.call_import(fma);
            a.movsd_m_x(RSP, ops + size * lane, 0);
        }
    }
    a.bind(done);
    for x in 0..14u8 {
        a.movups_x_m(x, RSP, xmms + 16 * i32::from(x));
    }
    for (i, r) in GPRS.into_iter().enumerate() {
        a.load_mem64(r, RSP, saved + 8 * i as i32);
    }
    a.mov_reg(RSP, RBP);
    a.pop(RBP);
    a.ret();
}

/// `acc = x * y + acc`, by the FMA3 instruction.
pub(super) fn emit_fma3(a: &mut X64Asm, x: u8, y: u8, acc: u8, lanes: i32, is_f32: bool) {
    match (lanes, is_f32) {
        (1, true) => a.vfmadd231ss(acc, x, y),
        (1, false) => a.vfmadd231sd(acc, x, y),
        (_, true) => a.vfmadd231ps_x(acc, x, y),
        (_, false) => a.vfmadd231pd_x(acc, x, y),
    }
}

/// `__flint_x64_clock_now_ns() -> rax` via `clock_gettime(CLOCK_MONOTONIC=1, &ts)`.
pub(super) fn emit_clock_now_ns(a: &mut X64Asm, lbl: Label) {
    a.bind(lbl);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.sub_imm32(RSP, 16);
    a.mov_imm64(RDI, 1); // CLOCK_MONOTONIC on Linux
    a.mov_reg(RSI, RSP);
    a.call_import("clock_gettime");
    a.load_mem64(RAX, RSP, 0); // tv_sec
    a.imul_imm32(RAX, RAX, 1_000_000_000);
    a.load_mem64(RCX, RSP, 8); // tv_nsec
    a.add_reg(RAX, RCX);
    a.add_imm32(RSP, 16);
    a.pop(RBP);
    a.ret();
}

/// `__flint_x64_print_u64(rdi = val)`: decimal print + `\n` to fd 1 via `write`.
pub(super) fn emit_print_u64(a: &mut X64Asm, lbl: Label) {
    let loop_lbl = a.new_label("x64_print_u64_loop");
    a.bind(lbl);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.sub_imm32(RSP, 48); // [rbp-48..rbp-1]
    a.mov_reg(RAX, RDI);  // value
    a.lea_rbp_disp(RSI, -1); // cursor at end
    a.mov_imm64(RCX, b'\n' as u64);
    a.store_mem8(RSI, 0, RCX);
    a.mov_imm64(R8, 1);   // len = 1
    a.mov_imm64(R9, 10);  // divisor = 10

    a.bind(loop_lbl);
    a.xor_reg(RDX, RDX);
    a.div_reg(R9);        // rax = q, rdx = rem
    a.add_imm32(RDX, b'0' as i32);
    a.sub_imm32(RSI, 1);
    a.store_mem8(RSI, 0, RDX);
    a.add_imm32(R8, 1);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::Ne, loop_lbl);

    a.mov_imm64(RDI, 1);  // stdout
    a.mov_reg(RDX, R8);   // len
    a.call_import("write");
    a.add_imm32(RSP, 48);
    a.pop(RBP);
    a.ret();
}

/// `__flint_x64_print_f64(xmm0 = val)`: `printf("%.17g\n", val)` + `fflush(NULL)`.
pub(super) fn emit_print_f64(a: &mut X64Asm, lbl: Label) {
    let fmt_off = a.add_cstr("%.17g\n");
    a.bind(lbl);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.lea_rip_rodata(RDI, fmt_off);
    a.mov_r32_imm32(RAX, 1); // 1 XMM register argument (SysV variadic ABI)
    a.call_import("printf");
    a.xor_reg(RDI, RDI);
    a.call_import("fflush");
    a.pop(RBP);
    a.ret();
}

/// `__flint_x64_print_str(rdi = ptr, rsi = len)`: write `[ptr..ptr+len]` to fd 1 via `write`.
pub(super) fn emit_print_str(a: &mut X64Asm, lbl: Label) {
    let done_lbl = a.new_label("x64_print_str_done");
    a.bind(lbl);
    a.test_reg(RSI, RSI);
    a.jcc(Cc::E, done_lbl);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.mov_reg(RDX, RSI);
    a.mov_reg(RSI, RDI);
    a.mov_imm64(RDI, 1);
    a.call_import("write");
    a.pop(RBP);
    a.bind(done_lbl);
    a.ret();
}

/// Default stack size (16 MiB) for spawned pthread workers.
const WORKER_STACK_BYTES: u64 = 16 * 1024 * 1024;

/// `__flint_x64_spawn_thread(rdi = fn_ptr, rsi = env_ptr) -> rax = pthread_t`:
/// Initializes a 16 MiB `pthread_attr_t`, calls `pthread_create(&tid, &attr, fn_ptr, env_ptr)`,
/// destroys `attr`, and returns `tid`.
pub(super) fn emit_spawn_thread(a: &mut X64Asm, lbl: Label) {
    // Frame (16-byte aligned RSP before every call):
    //   [rbp -  8]: saved r12 (fn_ptr)
    //   [rbp - 16]: saved r13 (env_ptr)
    //   [rbp - 80 .. rbp - 16): pthread_attr_t attr (64 B; sizeof == 56 on Linux glibc x86-64)
    //   [rbp - 96 .. rbp - 88): pthread_t tid
    a.bind(lbl);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.push(R12);
    a.push(R13);
    a.sub_imm32(RSP, 80);

    a.mov_reg(R12, RDI); // start_routine (fn_ptr)
    a.mov_reg(R13, RSI); // arg (env_ptr)
    a.xor_reg(RAX, RAX);
    a.store_rbp64(-96, RAX); // tid = 0 fallback if pthread_create fails

    // pthread_attr_init(&attr)
    a.lea_rbp_disp(RDI, -80);
    a.call_import("pthread_attr_init");

    // pthread_attr_setstacksize(&attr, 16 MiB)
    a.lea_rbp_disp(RDI, -80);
    a.mov_imm64(RSI, WORKER_STACK_BYTES);
    a.call_import("pthread_attr_setstacksize");

    // pthread_create(&tid, &attr, fn_ptr, env_ptr)
    a.lea_rbp_disp(RDI, -96); // &tid
    a.lea_rbp_disp(RSI, -80); // &attr
    a.mov_reg(RDX, R12);      // start_routine
    a.mov_reg(RCX, R13);      // arg
    a.call_import("pthread_create");

    // pthread_attr_destroy(&attr)
    a.lea_rbp_disp(RDI, -80);
    a.call_import("pthread_attr_destroy");

    a.load_rbp64(RAX, -96);
    a.add_imm32(RSP, 80);
    a.pop(R13);
    a.pop(R12);
    a.pop(RBP);
    a.ret();
}

/// `__flint_x64_mmap_file(rdi = path_cstr, rsi = out_pair_ptr)`:
/// `open` -> `lseek(SEEK_END)` -> `mmap(PROT_READ, MAP_PRIVATE)` -> `close`, stores `[ptr, len]`.
pub(super) fn emit_mmap_file(a: &mut X64Asm, lbl: Label) {
    let fail_lbl = a.new_label("x64_mmap_fail");
    let empty_lbl = a.new_label("x64_mmap_empty");
    let done_lbl = a.new_label("x64_mmap_done");

    a.bind(lbl);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.push(R12);
    a.push(R13);
    a.push(R14);
    a.push(R15);

    a.mov_reg(R12, RSI); // out_pair_ptr
    a.mov_imm64(RSI, 0); // O_RDONLY
    a.mov_imm64(RDX, 0);
    a.call_import("open");
    a.cmp_imm32(RAX, 0);
    a.jcc(Cc::L, fail_lbl);
    a.mov_reg(R13, RAX); // fd

    a.mov_reg(RDI, R13);
    a.mov_imm64(RSI, 0);
    a.mov_imm64(RDX, 2); // SEEK_END
    a.call_import("lseek");
    a.mov_reg(R14, RAX); // len
    a.test_reg(R14, R14);
    a.jcc(Cc::E, empty_lbl);

    a.mov_imm64(RDI, 0);
    a.mov_reg(RSI, R14);
    a.mov_imm64(RDX, 1); // PROT_READ
    a.mov_imm64(RCX, 2); // MAP_PRIVATE
    a.mov_reg(R8, R13);
    a.mov_imm64(R9, 0);
    a.call_import("mmap");
    a.mov_reg(R15, RAX); // ptr

    a.mov_reg(RDI, R13);
    a.call_import("close");
    a.store_mem64(R12, 0, R15);
    a.store_mem64(R12, 8, R14);
    a.jmp(done_lbl);

    a.bind(empty_lbl);
    a.mov_reg(RDI, R13);
    a.call_import("close");

    a.bind(fail_lbl);
    a.xor_reg(RAX, RAX);
    a.store_mem64(R12, 0, RAX);
    a.store_mem64(R12, 8, RAX);

    a.bind(done_lbl);
    a.pop(R15);
    a.pop(R14);
    a.pop(R13);
    a.pop(R12);
    a.pop(RBP);
    a.ret();
}

/// `__flint_x64_parse_threads(rdi = argv, rsi = argc) -> rax in 1..=64`.
pub(super) fn emit_parse_threads(a: &mut X64Asm, lbl: Label) {
    let parse_loop = a.new_label("x64_parse_thr_loop");
    let parse_done = a.new_label("x64_parse_thr_done");
    let default_one = a.new_label("x64_parse_thr_def1");

    a.bind(lbl);
    a.cmp_imm32(RSI, 3);
    a.jcc(Cc::B, default_one);
    a.load_mem64(RCX, RDI, 16); // argv[2]
    a.test_reg(RCX, RCX);
    a.jcc(Cc::E, default_one);
    a.xor_reg(RAX, RAX);
    a.bind(parse_loop);
    a.movzx_r64_rm8(RDX, RCX, 0);
    a.test_reg(RDX, RDX);
    a.jcc(Cc::E, parse_done);
    a.sub_imm32(RDX, b'0' as i32);
    a.cmp_imm32(RDX, 10);
    a.jcc(Cc::Ae, parse_done);
    a.imul_imm32(RAX, RAX, 10);
    a.add_reg(RAX, RDX);
    a.add_imm32(RCX, 1);
    a.jmp(parse_loop);

    a.bind(parse_done);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::E, default_one);
    a.mov_imm64(RDX, 64);
    a.cmp_reg(RAX, RDX);
    a.cmovcc_r_r(Cc::A, RAX, RDX);
    a.ret();

    a.bind(default_one);
    a.mov_imm64(RAX, 1);
    a.ret();
}

/// `__flint_x64_run_jobs_<callee>(rdi = jobs_ptr, rsi = count)` via `pthread_create`/`pthread_join`.
pub(super) fn emit_run_slice_jobs(a: &mut X64Asm, runner_lbl: Label, tramp_lbl: Label, callee_lbl: Label) {
    // 1. Pthread trampoline: rdi = job_ptr -> calls callee(job[0], job[1], job[2]), stores rax to *job[3]
    a.bind(tramp_lbl);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.push(R12);
    a.sub_imm32(RSP, 8); // 16-byte stack alignment
    a.mov_reg(R12, RDI);
    a.load_mem64(RDI, R12, 0);
    a.load_mem64(RSI, R12, 8);
    a.load_mem64(RDX, R12, 16);
    a.call_label(callee_lbl);
    a.load_mem64(RCX, R12, 24);
    a.store_mem64(RCX, 0, RAX);
    a.xor_reg(RAX, RAX);
    a.add_imm32(RSP, 8);
    a.pop(R12);
    a.pop(RBP);
    a.ret();

    // 2. Runner: rdi = jobs_ptr, rsi = count (dynamically allocates tids[count] on heap — no 64-thread cap!)
    let early_ret = a.new_label("x64_run_jobs_early_ret");
    let spawn_loop = a.new_label("x64_run_jobs_spawn");
    let spawn_attr_destroy = a.new_label("x64_run_jobs_attr_destroy");
    let spawn_done = a.new_label("x64_run_jobs_spawn_done");
    let join_loop = a.new_label("x64_run_jobs_join");
    let done_lbl = a.new_label("x64_run_jobs_done");
    let skip_free = a.new_label("x64_run_jobs_skip_free");

    a.bind(runner_lbl);
    a.test_reg(RSI, RSI);
    a.jcc(Cc::E, early_ret);
    // Frame (16-byte aligned RSP before every call):
    //   [rbp -  8 .. rbp - 32]: saved r12..r15
    //   [rbp - 96 .. rbp - 32): pthread_attr_t attr (64 B; sizeof == 56 on Linux glibc x86-64)
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.push(R12);
    a.push(R13);
    a.push(R14);
    a.push(R15);
    a.sub_imm32(RSP, 64);

    a.mov_reg(R12, RDI); // jobs_ptr
    a.mov_reg(R13, RSI); // count
    a.xor_reg(R15, R15); // tids_ptr = NULL

    // If count > 1, allocate tids = malloc(count * 8) and configure 16 MiB pthread_attr_t
    a.cmp_imm32(R13, 1);
    a.jcc(Cc::Be, spawn_done);
    a.mov_reg(RDI, R13);
    a.shl_imm(RDI, 3);
    a.call_import("malloc");
    a.mov_reg(R15, RAX); // tids_ptr

    a.lea_rbp_disp(RDI, -96);
    a.call_import("pthread_attr_init");
    a.lea_rbp_disp(RDI, -96);
    a.mov_imm64(RSI, WORKER_STACK_BYTES);
    a.call_import("pthread_attr_setstacksize");

    a.mov_imm64(R14, 1); // t = 1

    a.bind(spawn_loop);
    a.cmp_reg(R14, R13);
    a.jcc(Cc::Ae, spawn_attr_destroy);
    a.lea_scaled(RDI, R15, R14, 3); // &tids[t]
    a.lea_rbp_disp(RSI, -96);       // &attr (16 MiB stack)
    a.lea_rip_label(RDX, tramp_lbl);
    a.mov_reg(RCX, R14);
    a.shl_imm(RCX, 5);              // t * 32
    a.add_reg(RCX, R12);            // &jobs[t]
    a.call_import("pthread_create");
    a.add_imm32(R14, 1);
    a.jmp(spawn_loop);

    a.bind(spawn_attr_destroy);
    a.lea_rbp_disp(RDI, -96);
    a.call_import("pthread_attr_destroy");

    a.bind(spawn_done);
    // Execute job 0 on main thread
    a.load_mem64(RDI, R12, 0);
    a.load_mem64(RSI, R12, 8);
    a.load_mem64(RDX, R12, 16);
    a.call_label(callee_lbl);
    a.load_mem64(RCX, R12, 24);
    a.store_mem64(RCX, 0, RAX);

    // Join t = 1..count and free tids_ptr
    a.test_reg(R15, R15);
    a.jcc(Cc::E, skip_free);
    a.mov_imm64(R14, 1);
    a.bind(join_loop);
    a.cmp_reg(R14, R13);
    a.jcc(Cc::Ae, done_lbl);
    a.load_u64_sib(RDI, R15, R14);
    a.xor_reg(RSI, RSI);
    a.call_import("pthread_join");
    a.add_imm32(R14, 1);
    a.jmp(join_loop);

    a.bind(done_lbl);
    a.mov_reg(RDI, R15);
    a.call_import("free");

    a.bind(skip_free);
    a.add_imm32(RSP, 64);
    a.pop(R15);
    a.pop(R14);
    a.pop(R13);
    a.pop(R12);
    a.pop(RBP);
    a.bind(early_ret);
    a.ret();
}

