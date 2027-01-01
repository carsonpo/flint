//! Runtime helpers of Windows programs: start, output, clock, threads, files and libraries.
//!
//! The helpers that Flint code calls take their arguments like Flint functions (`rdi`, `rsi`, ...)
//! and call Windows with Microsoft's convention.

use super::win_abi::{SHADOW, WIN_ARG_GPRS};
use super::*;
use flint_core::pe::{Unwind, UnwindOp, STACK_RESERVE};

const KERNEL32: &str = "kernel32.dll";
const CP_UTF8: u64 = 65001;
const INFINITE: u64 = 0xFFFF_FFFF;
/// `GetStdHandle(STD_OUTPUT_HANDLE)`
const STD_OUTPUT: u64 = 0xFFFF_FFF5;
/// The DLLs that `dlsym` searches if it gets no library.
const DEFAULT_LIBS: &[u8] = b"ucrtbase.dll\0kernel32.dll\0ws2_32.dll\0user32.dll\0ntdll.dll\0\0";

#[derive(Clone, Copy)]
pub(super) struct WinLabels {
    windows: bool,
    pub(super) check_failed: Label,
    pub(super) probe_stack: Label,
    pub(super) join_thread: Label,
    argv: Label,
    write: Label,
    wide: Label,
    thread_entry: Label,
    dlopen: Label,
    dlsym: Label,
    dlclose: Label,
}

impl WinLabels {
    pub(super) fn new(a: &mut X64Asm) -> Self {
        let mut label = |name: &str| a.new_label(format!("__flint_win_{name}"));
        Self {
            check_failed: label("check_failed"),
            probe_stack: label("probe_stack"),
            join_thread: label("join_thread"),
            argv: label("argv"),
            write: label("write"),
            wide: label("wide"),
            thread_entry: label("thread_entry"),
            dlopen: label("dlopen"),
            dlsym: label("dlsym"),
            dlclose: label("dlclose"),
            windows: a.windows,
        }
    }

    /// The helper behind an import that no DLL has. The standard library uses
    /// `__flint_win_write`, so that programs write to the console in one way.
    pub(super) fn by_name(&self, import: &str) -> Option<Label> {
        if !self.windows {
            return None;
        }
        match import {
            "dlopen" => Some(self.dlopen),
            "dlsym" => Some(self.dlsym),
            "dlclose" => Some(self.dlclose),
            "__flint_win_write" => Some(self.write),
            _ => None,
        }
    }
}

/// An argument of a Windows call in a helper. A register must be one that is not an argument of
/// the same call.
enum Arg {
    Reg(u8),
    Imm(u64),
    /// The value at `[rbp + disp]`
    Load(i32),
    /// The address `rbp + disp`
    Addr(i32),
}
use Arg::*;

fn put_arg(a: &mut X64Asm, dst: u8, arg: &Arg) {
    match *arg {
        Reg(r) => a.mov_reg(dst, r),
        Imm(0) => a.xor_reg(dst, dst),
        Imm(v) => a.mov_imm64(dst, v),
        Load(disp) => a.load_rbp64(dst, disp),
        Addr(disp) => a.lea_rbp_disp(dst, disp),
    }
}

/// Call a Windows function. The frame must have `SHADOW` bytes and the stack arguments at `rsp`.
fn call(a: &mut X64Asm, dll: &str, sym: &str, args: &[Arg]) {
    for (i, arg) in args.iter().enumerate().skip(4) {
        put_arg(a, R10, arg);
        a.store_mem64(RSP, 8 * i as i32, R10);
    }
    for (arg, dst) in args.iter().zip(WIN_ARG_GPRS) {
        put_arg(a, dst, arg);
    }
    a.call_import(&format!("{dll}!{sym}"));
}

/// The frame of a helper: `rbp`, the saved registers, `locals` bytes, and room for calls with up
/// to 8 arguments. The locals are at `rbp - 8 * saved.len() - locals` and above.
struct Frame {
    saved: &'static [u8],
    bytes: i32,
}

impl Frame {
    fn open(a: &mut X64Asm, lbl: Label, saved: &'static [u8], locals: i32) -> Frame {
        a.bind(lbl);
        let begin = a.code.len();
        let mut ops = Vec::new();
        a.push(RBP);
        ops.push(((a.code.len() - begin) as u8, UnwindOp::Push(RBP)));
        a.mov_reg(RBP, RSP);
        for &r in saved {
            a.push(r);
            ops.push(((a.code.len() - begin) as u8, UnwindOp::Push(r)));
        }
        let pushed = 8 * saved.len() as i32;
        let bytes = ((pushed + locals + SHADOW + 32 + 15) & !15) - pushed;
        a.sub_imm32(RSP, bytes);
        ops.push(((a.code.len() - begin) as u8, UnwindOp::Alloc(bytes as u32)));
        a.unwind.push(Unwind { begin, end: begin, ops });
        Frame { saved, bytes }
    }

    fn close(self, a: &mut X64Asm) {
        a.add_imm32(RSP, self.bytes);
        for &r in self.saved.iter().rev() {
            a.pop(r);
        }
        a.pop(RBP);
        a.ret();
        win_abi::end_function(a);
    }
}

/// The entry of the program: `main(argc, argv)`, print what it returns, and exit with 0.
pub(super) fn emit_start(
    a: &mut X64Asm,
    lbl: Label,
    rt: &RuntimeLabels<'_>,
    main: Label,
    main_ret: SsaTy,
    needs_argv: bool,
) {
    let frame = Frame::open(a, lbl, &[], 0);
    if needs_argv {
        a.call_label(rt.win.argv); // rdi = argc, rsi = argv
    }
    a.call_label(main);
    match main_ret {
        SsaTy::I64 => {
            a.mov_reg(RDI, RAX);
            a.call_label(rt.print_u64);
        }
        SsaTy::F64 => a.call_label(rt.print_f64),
        SsaTy::F32 => {
            a.cvtss2sd(0, 0);
            a.call_label(rt.print_f64);
        }
        _ => {}
    }
    call(a, crate::win_libs::CRT, "exit", &[Imm(0)]);
    frame.close(a);
}

/// Emit the helpers that the code so far uses, and what these use themselves.
pub(super) fn emit_used(
    a: &mut X64Asm,
    rt: &RuntimeLabels<'_>,
    run_jobs: &[(Label, Label, Label, bool)],
) {
    let helpers: [(&str, Label, Emit); 13] = [
        // Each one only calls helpers below it.
        ("clock_now_ns", rt.clock_now_ns, emit_clock),
        ("print_u64", rt.print_u64, emit_print_u64),
        ("print_f64", rt.print_f64, emit_print_f64),
        ("print_str", rt.print_str, emit_print_str),
        ("mmap_file", rt.mmap_file, emit_mmap_file),
        ("spawn_thread", rt.spawn_thread, emit_spawn_thread),
        ("argv", rt.win.argv, emit_argv),
        ("write", rt.win.write, emit_write),
        ("dlopen", rt.win.dlopen, emit_dlopen),
        ("dlsym", rt.win.dlsym, emit_dlsym),
        ("dlclose", rt.win.dlclose, emit_dlclose),
        ("wide", rt.win.wide, emit_wide),
        ("thread_entry", rt.win.thread_entry, emit_thread_entry),
    ];
    for &(runner, entry, callee, callee_is_c) in run_jobs {
        emit_run_jobs(a, rt, runner, entry, callee, callee_is_c);
    }
    if a.is_used(rt.parse_threads) {
        emit_parse_threads(a, rt.parse_threads);
    }
    if a.is_used(rt.cpu_features) {
        emit_cpu_features(a, rt.cpu_features);
    }
    for (name, lbl, emit) in helpers {
        if a.is_used(lbl) {
            a.add_symbol(format!("__flint_win_{name}"), lbl);
            emit(a, rt, lbl);
        }
    }
    for (name, lbl, emit) in [
        ("join_thread", rt.win.join_thread, emit_join_thread as Emit),
        ("check_failed", rt.win.check_failed, emit_check_failed),
        ("probe_stack", rt.win.probe_stack, emit_probe_stack),
    ] {
        if a.is_used(lbl) {
            a.add_symbol(format!("__flint_win_{name}"), lbl);
            emit(a, rt, lbl);
        }
    }
}

type Emit = fn(&mut X64Asm, &RuntimeLabels<'_>, Label);

/// `check_failed(rdi = id)`: end the process at once, as the system call does on Linux. The caller
/// may have no frame.
fn emit_check_failed(a: &mut X64Asm, _: &RuntimeLabels<'_>, lbl: Label) {
    a.bind(lbl);
    a.and_imm32(RSP, -16);
    a.sub_imm32(RSP, SHADOW);
    call(a, KERNEL32, "TerminateProcess", &[Imm(u64::MAX), Reg(RDI)]);
    a.code.push(0xCC); // not reached
}

/// `probe_stack(rax = bytes)`: touch each page that a frame of `bytes` is going to cover, from the
/// top, because Windows adds stack only one page below the last. Changes `r10` and `r11` only.
fn emit_probe_stack(a: &mut X64Asm, _: &RuntimeLabels<'_>, lbl: Label) {
    let page = a.new_label("win_probe_page");
    a.bind(lbl);
    a.mov_reg(R10, RSP);
    a.mov_reg(R11, RSP);
    a.sub_reg(R11, RAX);
    a.and_imm32(R10, -4096);
    a.and_imm32(R11, -4096);
    a.bind(page);
    a.sub_imm32(R10, 4096);
    a.touch_mem8(R10);
    a.cmp_reg(R10, R11);
    a.jcc(Cc::A, page);
    a.ret();
}

/// `clock_now_ns() -> rax` from the performance counter.
fn emit_clock(a: &mut X64Asm, _: &RuntimeLabels<'_>, lbl: Label) {
    let f = Frame::open(a, lbl, &[], 16);
    call(a, KERNEL32, "QueryPerformanceCounter", &[Addr(-8)]);
    call(a, KERNEL32, "QueryPerformanceFrequency", &[Addr(-16)]);
    a.load_rbp64(R8, -16);
    a.load_rbp64(RAX, -8);
    a.xor_reg(RDX, RDX);
    a.div_reg(R8);
    a.imul_imm32(R9, RAX, 1_000_000_000); // whole seconds
    a.imul_imm32(RAX, RDX, 1_000_000_000);
    a.xor_reg(RDX, RDX);
    a.div_reg(R8);
    a.add_reg(RAX, R9);
    f.close(a);
}

/// `print_u64(rdi = value)`: the decimal digits and a line end.
fn emit_print_u64(a: &mut X64Asm, rt: &RuntimeLabels<'_>, lbl: Label) {
    let digit = a.new_label("win_print_u64_digit");
    let f = Frame::open(a, lbl, &[], 32);
    a.mov_reg(RAX, RDI);
    a.lea_rbp_disp(RDI, -1);
    a.mov_imm64(RCX, b'\n' as u64);
    a.store_mem8(RDI, 0, RCX);
    a.mov_imm64(RSI, 1);
    a.mov_imm64(R9, 10);
    a.bind(digit);
    a.xor_reg(RDX, RDX);
    a.div_reg(R9);
    a.add_imm32(RDX, b'0' as i32);
    a.sub_imm32(RDI, 1);
    a.store_mem8(RDI, 0, RDX);
    a.add_imm32(RSI, 1);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::Ne, digit);
    a.call_label(rt.print_str);
    f.close(a);
}

/// `print_f64(xmm0 = value)`: `%.17g` and a line end.
fn emit_print_f64(a: &mut X64Asm, rt: &RuntimeLabels<'_>, lbl: Label) {
    let fmt = a.add_cstr("%.17g\n");
    let nan = a.add_cstr("nan\n");
    let minus_nan = a.add_cstr("-nan\n");
    let number = a.new_label("win_print_f64_number");
    let print = a.new_label("win_print_f64_print");
    let f = Frame::open(a, lbl, &[], 80); // the value, then 64 characters
    a.movsd_m_x(RBP, -8, 0);
    // The C library of Windows writes `-nan(ind)`.
    a.ucomisd(0, 0);
    a.jcc(Cc::Np, number);
    a.lea_rip_rodata(RDI, nan);
    a.mov_imm64(RSI, 4);
    a.load_rbp64(RAX, -8);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::Ns, print);
    a.lea_rip_rodata(RDI, minus_nan);
    a.mov_imm64(RSI, 5);
    a.jmp(print);
    a.bind(number);
    a.lea_rip_rodata(RAX, fmt);
    // __stdio_common_vsprintf(options, buffer, size, format, locale, arguments)
    call(
        a,
        crate::win_libs::CRT,
        "__stdio_common_vsprintf",
        &[Imm(0), Addr(-80), Imm(64), Reg(RAX), Imm(0), Addr(-8)],
    );
    a.lea_rbp_disp(RDI, -80);
    a.mov_reg(RSI, RAX);
    a.bind(print);
    a.call_label(rt.print_str);
    f.close(a);
}

/// `print_str(rdi = address, rsi = bytes)`: write all of it to the standard output.
fn emit_print_str(a: &mut X64Asm, rt: &RuntimeLabels<'_>, lbl: Label) {
    let more = a.new_label("win_print_str_more");
    let done = a.new_label("win_print_str_done");
    let f = Frame::open(a, lbl, &[RBX, R12, R13], 0);
    a.mov_reg(RBX, RDI);
    a.mov_reg(R12, RSI);
    call(a, KERNEL32, "GetStdHandle", &[Imm(STD_OUTPUT)]);
    a.mov_reg(R13, RAX);
    a.bind(more);
    a.test_reg(R12, R12);
    a.jcc(Cc::E, done);
    a.mov_reg(RDI, R13);
    a.mov_reg(RSI, RBX);
    a.mov_reg(RDX, R12);
    a.call_label(rt.win.write);
    a.cmp_imm32(RAX, 0);
    a.jcc(Cc::Le, done);
    a.add_reg(RBX, RAX);
    a.sub_reg(R12, RAX);
    a.jmp(more);
    a.bind(done);
    f.close(a);
}

/// Most bytes of text that one call writes to a console.
const CONSOLE_CHUNK: i32 = 1024;

/// `write(rdi = handle, rsi = address, rdx = bytes) -> rax`: how many bytes were written, or -1
/// with the reason in `GetLastError`. A console gets UTF-16, because its code page is rarely
/// UTF-8; everything else gets the bytes as they are.
fn emit_write(a: &mut X64Asm, _: &RuntimeLabels<'_>, lbl: Label) {
    let console = a.new_label("win_write_console");
    let back = a.new_label("win_write_char_start");
    let whole = a.new_label("win_write_whole");
    let fail = a.new_label("win_write_fail");
    let done = a.new_label("win_write_done");
    let small = a.new_label("win_write_small");
    let count_at = -40;
    let wide_at = count_at - 2 * CONSOLE_CHUNK;
    // Saved registers in rbp-24..rbp; count; the UTF-16 text.
    let f = Frame::open(a, lbl, &[RBX, R12, R13], 16 + 2 * CONSOLE_CHUNK);
    a.mov_reg(RBX, RDI);
    a.mov_reg(R12, RSI);
    a.mov_reg(R13, RDX);
    a.xor_reg(RAX, RAX);
    a.store_rbp64(count_at, RAX);
    call(a, KERNEL32, "GetConsoleMode", &[Reg(RBX), Addr(count_at)]);
    a.mov_r32_r32(RAX, RAX);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::Ne, console);

    // `WriteFile` takes a 32-bit count.
    a.mov_imm64(RAX, 1 << 30);
    a.cmp_reg(R13, RAX);
    a.cmovcc_r_r(Cc::A, R13, RAX);
    a.xor_reg(RAX, RAX);
    a.store_rbp64(count_at, RAX);
    call(a, KERNEL32, "WriteFile", &[Reg(RBX), Reg(R12), Reg(R13), Addr(count_at), Imm(0)]);
    a.mov_r32_r32(RAX, RAX);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::E, fail);
    a.load_rbp64(RAX, count_at);
    a.jmp(done);

    a.bind(console);
    a.cmp_imm32(R13, CONSOLE_CHUNK);
    a.jcc(Cc::Be, small);
    a.mov_imm64(R13, CONSOLE_CHUNK as u64);
    // Do not cut a character: go back to the first byte of the one at the end.
    a.bind(back);
    a.load_u8_sib(RAX, R12, R13);
    a.and_imm32(RAX, 0xC0);
    a.cmp_imm32(RAX, 0x80);
    a.jcc(Cc::Ne, whole);
    a.sub_imm32(R13, 1);
    a.cmp_imm32(R13, CONSOLE_CHUNK - 4);
    a.jcc(Cc::A, back);
    a.bind(small);
    a.bind(whole);
    a.xor_reg(RAX, RAX);
    a.test_reg(R13, R13);
    a.jcc(Cc::E, done);
    call(
        a,
        KERNEL32,
        "MultiByteToWideChar",
        &[Imm(CP_UTF8), Imm(0), Reg(R12), Reg(R13), Addr(wide_at), Imm(CONSOLE_CHUNK as u64)],
    );
    a.mov_r32_r32(RAX, RAX);
    call(a, KERNEL32, "WriteConsoleW", &[Reg(RBX), Addr(wide_at), Reg(RAX), Addr(count_at), Imm(0)]);
    a.mov_r32_r32(RAX, RAX);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::E, fail);
    a.mov_reg(RAX, R13);
    a.jmp(done);

    a.bind(fail);
    a.mov_imm64(RAX, u64::MAX);
    a.bind(done);
    f.close(a);
}

/// `wide(rdi = UTF-8 text with a zero at the end) -> rax`: the same in UTF-16, from `malloc`.
fn emit_wide(a: &mut X64Asm, _: &RuntimeLabels<'_>, lbl: Label) {
    let f = Frame::open(a, lbl, &[RBX, R12, R13], 0);
    a.mov_reg(RBX, RDI);
    let all = u32::MAX as u64;
    call(
        a,
        KERNEL32,
        "MultiByteToWideChar",
        &[Imm(CP_UTF8), Imm(0), Reg(RBX), Imm(all), Imm(0), Imm(0)],
    );
    a.mov_r32_r32(R12, RAX);
    a.lea_scaled(RAX, R12, R12, 0);
    call(a, crate::win_libs::CRT, "malloc", &[Reg(RAX)]);
    a.mov_reg(R13, RAX);
    call(
        a,
        KERNEL32,
        "MultiByteToWideChar",
        &[Imm(CP_UTF8), Imm(0), Reg(RBX), Imm(all), Reg(R13), Reg(R12)],
    );
    a.mov_reg(RAX, R13);
    f.close(a);
}

/// `argv() -> rdi = argc, rsi = argv`: the arguments in UTF-8, in memory that stays.
fn emit_argv(a: &mut X64Asm, _: &RuntimeLabels<'_>, lbl: Label) {
    let next = a.new_label("win_argv_next");
    let done = a.new_label("win_argv_done");
    let crt = crate::win_libs::CRT;
    let f = Frame::open(a, lbl, &[RBX, R12, R13, R14, R15], 16);
    let size_at = -56;
    call(a, crt, "_configure_wide_argv", &[Imm(1)]); // split, but do not expand `*`
    call(a, crt, "__p___argc", &[]);
    a.load_mem32(RBX, RAX, 0);
    call(a, crt, "__p___wargv", &[]);
    a.load_mem64(R12, RAX, 0);
    a.mov_reg(RAX, RBX);
    a.add_imm32(RAX, 1);
    call(a, crt, "calloc", &[Reg(RAX), Imm(8)]);
    a.mov_reg(R13, RAX);
    a.xor_reg(R14, R14);
    a.bind(next);
    a.cmp_reg(R14, RBX);
    a.jcc(Cc::Ae, done);
    a.load_u64_sib(R15, R12, R14);
    let all = u32::MAX as u64;
    call(
        a,
        KERNEL32,
        "WideCharToMultiByte",
        &[Imm(CP_UTF8), Imm(0), Reg(R15), Imm(all), Imm(0), Imm(0), Imm(0), Imm(0)],
    );
    a.mov_r32_r32(RAX, RAX);
    a.store_rbp64(size_at, RAX);
    call(a, crt, "malloc", &[Reg(RAX)]);
    a.store_u64_sib(R13, R14, RAX);
    call(
        a,
        KERNEL32,
        "WideCharToMultiByte",
        &[Imm(CP_UTF8), Imm(0), Reg(R15), Imm(all), Reg(RAX), Load(size_at), Imm(0), Imm(0)],
    );
    a.add_imm32(R14, 1);
    a.jmp(next);
    a.bind(done);
    a.mov_reg(RDI, RBX);
    a.mov_reg(RSI, R13);
    f.close(a);
}

/// `spawn_thread(rdi = function, rsi = environment) -> rax = thread handle`, with a 16 MiB stack.
fn emit_spawn_thread(a: &mut X64Asm, rt: &RuntimeLabels<'_>, lbl: Label) {
    let f = Frame::open(a, lbl, &[RBX, R12], 0);
    a.mov_reg(RBX, RDI);
    a.mov_reg(R12, RSI);
    call(a, crate::win_libs::CRT, "malloc", &[Imm(16)]);
    a.store_mem64(RAX, 0, RBX);
    a.store_mem64(RAX, 8, R12);
    a.mov_reg(RBX, RAX);
    a.lea_rip_label(R11, rt.win.thread_entry);
    create_thread(a, R11, RBX);
    f.close(a);
}

/// `CreateThread(entry(param)) -> rax`
fn create_thread(a: &mut X64Asm, entry: u8, param: u8) {
    const STACK_SIZE_PARAM_IS_A_RESERVATION: u64 = 0x1_0000;
    call(
        a,
        KERNEL32,
        "CreateThread",
        &[
            Imm(0),
            Imm(STACK_RESERVE),
            Reg(entry),
            Reg(param),
            Imm(STACK_SIZE_PARAM_IS_A_RESERVATION),
            Imm(0),
        ],
    );
}

/// What a new thread runs: `thread_entry(rcx = { function, environment })`.
fn emit_thread_entry(a: &mut X64Asm, _: &RuntimeLabels<'_>, lbl: Label) {
    let f = Frame::open(a, lbl, &[RBX, R12, RSI, RDI], 0);
    a.load_mem64(RBX, RCX, 0);
    a.load_mem64(R12, RCX, 8);
    a.call_import(&format!("{}!free", crate::win_libs::CRT));
    a.mov_reg(RDI, R12);
    a.call_reg(RBX);
    a.xor_reg(RAX, RAX);
    f.close(a);
}

/// `join_thread(rdi = thread handle)`
fn emit_join_thread(a: &mut X64Asm, _: &RuntimeLabels<'_>, lbl: Label) {
    let f = Frame::open(a, lbl, &[RBX], 0);
    a.mov_reg(RBX, RDI);
    call(a, KERNEL32, "WaitForSingleObject", &[Reg(RBX), Imm(INFINITE)]);
    call(a, KERNEL32, "CloseHandle", &[Reg(RBX)]);
    f.close(a);
}

/// `run_jobs(rdi = jobs, rsi = count)`: call `callee(job[0], job[1], job[2])` for each job and
/// store the result at `job[3]`; the first one on this thread, the others on new ones.
fn emit_run_jobs(
    a: &mut X64Asm,
    rt: &RuntimeLabels<'_>,
    runner: Label,
    entry: Label,
    callee: Label,
    callee_is_c: bool,
) {
    let run = |a: &mut X64Asm, job: u8| {
        let regs: &[u8] = if callee_is_c { &WIN_ARG_GPRS } else { &ARG_GPRS };
        for (k, &r) in regs[..3].iter().enumerate() {
            a.load_mem64(r, job, 8 * k as i32);
        }
        a.call_label(callee);
        a.load_mem64(RCX, job, 24);
        a.store_mem64(RCX, 0, RAX);
    };

    let f = Frame::open(a, entry, &[RBX, RSI, RDI], 0);
    a.mov_reg(RBX, RCX);
    run(a, RBX);
    a.xor_reg(RAX, RAX);
    f.close(a);

    let spawn = a.new_label("win_run_jobs_spawn");
    let first = a.new_label("win_run_jobs_first");
    let join = a.new_label("win_run_jobs_join");
    let joined = a.new_label("win_run_jobs_joined");
    let done = a.new_label("win_run_jobs_done");
    let f = Frame::open(a, runner, &[RBX, R12, R13, R14], 0);
    a.mov_reg(RBX, RDI);
    a.mov_reg(R12, RSI);
    a.test_reg(R12, R12);
    a.jcc(Cc::E, done);
    call(a, crate::win_libs::CRT, "calloc", &[Reg(R12), Imm(8)]);
    a.mov_reg(R13, RAX); // thread handles
    a.mov_imm64(R14, 1);
    a.bind(spawn);
    a.cmp_reg(R14, R12);
    a.jcc(Cc::Ae, first);
    a.mov_reg(RAX, R14);
    a.shl_imm(RAX, 5);
    a.add_reg(RAX, RBX); // 32 bytes for each job
    a.lea_rip_label(R11, entry);
    create_thread(a, R11, RAX);
    a.store_u64_sib(R13, R14, RAX);
    a.add_imm32(R14, 1);
    a.jmp(spawn);
    a.bind(first);
    run(a, RBX);
    a.mov_imm64(R14, 1);
    a.bind(join);
    a.cmp_reg(R14, R12);
    a.jcc(Cc::Ae, joined);
    a.load_u64_sib(RDI, R13, R14);
    a.call_label(rt.win.join_thread);
    a.add_imm32(R14, 1);
    a.jmp(join);
    a.bind(joined);
    call(a, crate::win_libs::CRT, "free", &[Reg(R13)]);
    a.bind(done);
    f.close(a);
}

/// `mmap_file(rdi = path, rsi = out)`: map the file for reading and store its address and size at
/// `out`, or zeros.
fn emit_mmap_file(a: &mut X64Asm, rt: &RuntimeLabels<'_>, lbl: Label) {
    const GENERIC_READ: u64 = 0x8000_0000;
    const SHARE_ALL: u64 = 7;
    const OPEN_EXISTING: u64 = 3;
    const PAGE_READONLY: u64 = 2;
    const FILE_MAP_READ: u64 = 4;
    let close_file = a.new_label("win_mmap_close");
    let done = a.new_label("win_mmap_done");
    let f = Frame::open(a, lbl, &[RBX, R12, R13, R14], 16);
    let size_at = -48;
    a.mov_reg(RBX, RSI);
    a.xor_reg(RAX, RAX);
    a.store_mem64(RBX, 0, RAX);
    a.store_mem64(RBX, 8, RAX);
    a.store_rbp64(size_at, RAX);
    a.call_label(rt.win.wide);
    a.mov_reg(R12, RAX);
    call(
        a,
        KERNEL32,
        "CreateFileW",
        &[
            Reg(R12),
            Imm(GENERIC_READ),
            Imm(SHARE_ALL),
            Imm(0),
            Imm(OPEN_EXISTING),
            Imm(0x80), // FILE_ATTRIBUTE_NORMAL
            Imm(0),
        ],
    );
    a.mov_reg(R13, RAX);
    call(a, crate::win_libs::CRT, "free", &[Reg(R12)]);
    a.cmp_imm32(R13, -1);
    a.jcc(Cc::E, done);
    call(a, KERNEL32, "GetFileSizeEx", &[Reg(R13), Addr(size_at)]);
    a.load_rbp64(RAX, size_at);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::E, close_file);
    call(
        a,
        KERNEL32,
        "CreateFileMappingW",
        &[Reg(R13), Imm(0), Imm(PAGE_READONLY), Imm(0), Imm(0), Imm(0)],
    );
    a.mov_reg(R14, RAX);
    a.test_reg(R14, R14);
    a.jcc(Cc::E, close_file);
    call(
        a,
        KERNEL32,
        "MapViewOfFile",
        &[Reg(R14), Imm(FILE_MAP_READ), Imm(0), Imm(0), Imm(0)],
    );
    a.mov_reg(R12, RAX);
    call(a, KERNEL32, "CloseHandle", &[Reg(R14)]);
    a.test_reg(R12, R12);
    a.jcc(Cc::E, close_file);
    a.store_mem64(RBX, 0, R12);
    a.load_rbp64(RAX, size_at);
    a.store_mem64(RBX, 8, RAX);
    a.bind(close_file);
    call(a, KERNEL32, "CloseHandle", &[Reg(R13)]);
    a.bind(done);
    f.close(a);
}

/// `dlopen(rdi = path) -> rax = module`
fn emit_dlopen(a: &mut X64Asm, rt: &RuntimeLabels<'_>, lbl: Label) {
    let next = a.new_label("win_dlopen_next");
    let keep = a.new_label("win_dlopen_keep");
    let load = a.new_label("win_dlopen_load");
    let f = Frame::open(a, lbl, &[RBX, R12], 0);
    a.call_label(rt.win.wide);
    a.mov_reg(RBX, RAX);
    // `LoadLibraryW` wants `\` between folders.
    a.mov_reg(RCX, RBX);
    a.mov_imm64(R8, b'\\' as u64);
    a.bind(next);
    a.movzx_r64_rm16(RDX, RCX, 0);
    a.test_reg(RDX, RDX);
    a.jcc(Cc::E, load);
    a.cmp_imm32(RDX, b'/' as i32);
    a.jcc(Cc::Ne, keep);
    a.store_mem16(RCX, 0, R8);
    a.bind(keep);
    a.add_imm32(RCX, 2);
    a.jmp(next);
    a.bind(load);
    call(a, KERNEL32, "LoadLibraryW", &[Reg(RBX)]);
    a.mov_reg(R12, RAX);
    call(a, crate::win_libs::CRT, "free", &[Reg(RBX)]);
    a.mov_reg(RAX, R12);
    f.close(a);
}

/// `dlsym(rdi = module, rsi = name) -> rax`. Without a module, look in the usual DLLs.
fn emit_dlsym(a: &mut X64Asm, _: &RuntimeLabels<'_>, lbl: Label) {
    let libs = a.add_rodata(DEFAULT_LIBS);
    let next = a.new_label("win_dlsym_next");
    let skip = a.new_label("win_dlsym_skip");
    let search = a.new_label("win_dlsym_search");
    let done = a.new_label("win_dlsym_done");
    let f = Frame::open(a, lbl, &[RBX, R12], 0);
    a.mov_reg(RBX, RDI);
    a.mov_reg(R12, RSI);
    a.test_reg(RBX, RBX);
    a.jcc(Cc::E, search);
    call(a, KERNEL32, "GetProcAddress", &[Reg(RBX), Reg(R12)]);
    a.jmp(done);
    a.bind(search);
    a.lea_rip_rodata(RBX, libs);
    a.bind(next);
    a.movzx_r64_rm8(RAX, RBX, 0);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::E, done);
    call(a, KERNEL32, "GetModuleHandleA", &[Reg(RBX)]);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::E, skip);
    call(a, KERNEL32, "GetProcAddress", &[Reg(RAX), Reg(R12)]);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::Ne, done);
    a.bind(skip);
    a.movzx_r64_rm8(RAX, RBX, 0);
    a.add_imm32(RBX, 1);
    a.test_reg(RAX, RAX);
    a.jcc(Cc::Ne, skip);
    a.jmp(next);
    a.bind(done);
    f.close(a);
}

/// `dlclose(rdi = module) -> rax`: 0 if it worked, as on other systems.
fn emit_dlclose(a: &mut X64Asm, _: &RuntimeLabels<'_>, lbl: Label) {
    let f = Frame::open(a, lbl, &[], 0);
    call(a, KERNEL32, "FreeLibrary", &[Reg(RDI)]);
    a.mov_r32_r32(RAX, RAX);
    a.test_reg(RAX, RAX);
    a.setcc_zext(RAX, Cc::E);
    f.close(a);
}
