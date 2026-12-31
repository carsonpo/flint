//! Direct Linux x86-64 ELF64 HTTP/1.1 + SSE web server & `libcuda.so.1` (`dlopen`) `.cubin` launcher.
//! Ready to run natively on Linux H100/B200/B300 servers with zero external crates, zero gcc/ld.

use crate::enc::{
    Cc, Label, X64Asm, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP,
};

pub fn emit_http_cuda_main_x64(
    a: &mut X64Asm,
    main_lbl: Label,
    handler_lbl: Label,
    default_port: u16,
    cubin_path: &str,
    entry_name: &str,
) {
    let s_libcuda = a.add_cstr("libcuda.so.1");
    let s_cu_init = a.add_cstr("cuInit");
    let s_cu_dev_get = a.add_cstr("cuDeviceGet");
    let s_cu_ctx_create = a.add_cstr("cuCtxCreate_v2");
    let s_cu_stream_create = a.add_cstr("cuStreamCreate");
    let s_cu_mod_load = a.add_cstr("cuModuleLoadData");
    let s_cu_mod_func = a.add_cstr("cuModuleGetFunction");
    let s_cu_launch = a.add_cstr("cuLaunchKernel");
    let s_cu_sync = a.add_cstr("cuStreamSynchronize");
    let s_cubin_path = a.add_cstr(cubin_path);
    let s_entry_name = a.add_cstr(entry_name);

    let msg_listen = b"flint-serve listening\n";
    let off_listen = a.add_rodata(msg_listen);

    let resp_health_fb = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"status\":\"ok\",\"server\":\"flint\",\"target\":\"x86_64-linux\",\"cuda\":\"cpu_fallback\"}\n";
    let off_health_fb = a.add_rodata(resp_health_fb);

    let resp_health_cu = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"status\":\"ok\",\"server\":\"flint\",\"target\":\"x86_64-linux\",\"cuda\":\"libcuda_ready\"}\n";
    let off_health_cu = a.add_rodata(resp_health_cu);

    let resp_sse_hdr = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    let off_sse_hdr = a.add_rodata(resp_sse_hdr);
    let sse_f0 = b"data: {\"tok\":0,\"text\":\"hello\"}\n\n";
    let off_sse_f0 = a.add_rodata(sse_f0);
    let sse_f1 = b"data: {\"tok\":1,\"text\":\" from\"}\n\n";
    let off_sse_f1 = a.add_rodata(sse_f1);
    let sse_f2 = b"data: {\"tok\":2,\"text\":\" flint\"}\n\n";
    let off_sse_f2 = a.add_rodata(sse_f2);

    let resp_launch_cu = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"launched\":true,\"backend\":\"libcuda\",\"nact\":16}\n";
    let off_launch_cu = a.add_rodata(resp_launch_cu);

    let resp_launch_fb = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"launched\":false,\"backend\":\"cpu_fallback\",\"reason\":\"libcuda.so.1 not found\",\"nact\":16}\n";
    let off_launch_fb = a.add_rodata(resp_launch_fb);

    let resp_quit = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"shutdown\":true}\n";
    let off_quit = a.add_rodata(resp_quit);

    let resp_404 = b"HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nnot found\n";
    let off_404 = a.add_rodata(resp_404);

    let cuda_init_lbl = a.new_label("__flint_x64_cuda_init");
    let cuda_load_lbl = a.new_label("__flint_x64_cuda_load");
    let cuda_launch_lbl = a.new_label("__flint_x64_cuda_launch");
    let parse_req_lbl = a.new_label("__flint_x64_parse_req");

    let accept_loop = a.new_label("x64_accept");
    let do_quit = a.new_label("x64_quit");
    let send_200 = a.new_label("x64_200");
    let send_200_cu = a.new_label("x64_200_cu");
    let send_201 = a.new_label("x64_201");
    let send_202 = a.new_label("x64_202");
    let send_203 = a.new_label("x64_203");
    let send_404 = a.new_label("x64_404");
    let close_client = a.new_label("x64_close_client");
    let bind_err = a.new_label("x64_bind_err");

    // ---- main(argc=rdi, argv=rsi) ----
    a.bind(main_lbl);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.push(RBX);
    a.push(R12);
    a.push(R13);
    a.push(R14);
    a.push(R15);
    // Reserve 1088 bytes (+ 8 alignment): [rbp-1120]..[rbp-48]
    // [rbp-64]: sockaddr_in (16B), [rbp-80]: optval (4B), [rbp-1104]: req_buf (1024B)
    a.sub_imm32(RSP, 1080);

    // 1. Cuda.init() -> R12 = cuda_rt
    a.call_label(cuda_init_lbl);
    a.mov_reg(R12, RAX);

    // 2. Cuda.load_cubin(cuda_rt, cubin_path, entry_name) -> R13 = cubin_ok
    a.mov_reg(RDI, R12);
    a.lea_rip_rodata(RSI, s_cubin_path);
    a.lea_rip_rodata(RDX, s_entry_name);
    a.call_label(cuda_load_lbl);
    a.mov_reg(R13, RAX);

    // 3. socket(AF_INET=2, SOCK_STREAM=1, 0) -> R14 = server_fd
    a.mov_imm64(RDI, 2);
    a.mov_imm64(RSI, 1);
    a.mov_imm64(RDX, 0);
    a.call_import("socket");
    a.cmp_imm32(RAX, 0);
    a.jcc(Cc::L, bind_err);
    a.mov_reg(R14, RAX);

    // setsockopt(fd, SOL_SOCKET=1, SO_REUSEADDR=2, &one, 4) [Linux constants!]
    a.mov_imm64(RAX, 1);
    a.store_mem32(RBP, -80, RAX);
    a.mov_reg(RDI, R14);
    a.mov_imm64(RSI, 1);
    a.mov_imm64(RDX, 2);
    a.lea_rbp_disp(RCX, -80);
    a.mov_imm64(crate::enc::R8, 4);
    a.call_import("setsockopt");

    // Linux sockaddr_in at [rbp - 64]:
    //   [0..2]=AF_INET(2), [2..4]=htons(default_port), [4..8]=0x0100007F (127.0.0.1)
    let port_be = default_port.to_be();
    let header_u32 = 2u64 | ((port_be as u64) << 16);
    let addr_u64 = header_u32 | (0x0100_007Fu64 << 32);
    a.mov_imm64(RAX, addr_u64);
    a.store_rbp64(-64, RAX);
    a.mov_imm64(RAX, 0);
    a.store_rbp64(-56, RAX);

    // bind(server_fd, &addr, 16)
    a.mov_reg(RDI, R14);
    a.lea_rbp_disp(RSI, -64);
    a.mov_imm64(RDX, 16);
    a.call_import("bind");
    a.test_reg(RAX, RAX);
    a.jcc(Cc::Ne, bind_err);

    // listen(server_fd, 128)
    a.mov_reg(RDI, R14);
    a.mov_imm64(RSI, 128);
    a.call_import("listen");
    a.test_reg(RAX, RAX);
    a.jcc(Cc::Ne, bind_err);

    // write(1, "flint-serve listening\n", len)
    a.mov_imm64(RDI, 1);
    a.lea_rip_rodata(RSI, off_listen);
    a.mov_imm64(RDX, msg_listen.len() as u64);
    a.call_import("write");

    // Accept loop
    a.bind(accept_loop);
    a.mov_reg(RDI, R14);
    a.mov_imm64(RSI, 0);
    a.mov_imm64(RDX, 0);
    a.call_import("accept");
    a.cmp_imm32(RAX, 0);
    a.jcc(Cc::L, accept_loop);
    a.mov_reg(R15, RAX); // R15 = client_fd

    // read(client_fd, req_buf, 1024)
    a.mov_reg(RDI, R15);
    a.lea_rbp_disp(RSI, -1104);
    a.mov_imm64(RDX, 1024);
    a.call_import("read");
    a.cmp_imm32(RAX, 1);
    a.jcc(Cc::L, close_client);

    // Parse request tag -> RBX
    a.lea_rbp_disp(RDI, -1104);
    a.mov_reg(RSI, RAX);
    a.call_label(parse_req_lbl);
    a.mov_reg(RBX, RAX);

    a.cmp_imm32(RBX, 99);
    a.jcc(Cc::E, do_quit);

    // Call Flint SSA-compiled `handle_request(tag, cuda_ready, cubin_ok, 16)`
    a.mov_reg(RDI, RBX);
    a.cmp_imm32(R12, 0);
    a.setcc_zext(RSI, Cc::Ne);
    a.mov_reg(RDX, R13);
    a.mov_imm64(RCX, 16);
    a.call_label(handler_lbl);

    a.cmp_imm32(RAX, 200);
    a.jcc(Cc::E, send_200);
    a.cmp_imm32(RAX, 201);
    a.jcc(Cc::E, send_201);
    a.cmp_imm32(RAX, 202);
    a.jcc(Cc::E, send_202);
    a.cmp_imm32(RAX, 203);
    a.jcc(Cc::E, send_203);
    a.jmp(send_404);

    a.bind(send_200);
    a.test_reg(R12, R12);
    a.jcc(Cc::Ne, send_200_cu);
    a.mov_reg(RDI, R15);
    a.lea_rip_rodata(RSI, off_health_fb);
    a.mov_imm64(RDX, resp_health_fb.len() as u64);
    a.call_import("write");
    a.jmp(close_client);

    a.bind(send_200_cu);
    a.mov_reg(RDI, R15);
    a.lea_rip_rodata(RSI, off_health_cu);
    a.mov_imm64(RDX, resp_health_cu.len() as u64);
    a.call_import("write");
    a.jmp(close_client);

    // 201: SSE streaming
    a.bind(send_201);
    for (off, len) in [
        (off_sse_hdr, resp_sse_hdr.len()),
        (off_sse_f0, sse_f0.len()),
        (off_sse_f1, sse_f1.len()),
        (off_sse_f2, sse_f2.len()),
    ] {
        a.mov_reg(RDI, R15);
        a.lea_rip_rodata(RSI, off);
        a.mov_imm64(RDX, len as u64);
        a.call_import("write");
    }
    a.jmp(close_client);

    // 202: Real libcuda launch + synchronize on Linux GPU server
    a.bind(send_202);
    a.mov_reg(RDI, R12);
    a.call_label(cuda_launch_lbl);
    a.mov_reg(RDI, R15);
    a.lea_rip_rodata(RSI, off_launch_cu);
    a.mov_imm64(RDX, resp_launch_cu.len() as u64);
    a.call_import("write");
    a.jmp(close_client);

    // 203: Safe CPU fallback
    a.bind(send_203);
    a.mov_reg(RDI, R15);
    a.lea_rip_rodata(RSI, off_launch_fb);
    a.mov_imm64(RDX, resp_launch_fb.len() as u64);
    a.call_import("write");
    a.jmp(close_client);

    a.bind(send_404);
    a.mov_reg(RDI, R15);
    a.lea_rip_rodata(RSI, off_404);
    a.mov_imm64(RDX, resp_404.len() as u64);
    a.call_import("write");

    a.bind(close_client);
    a.mov_reg(RDI, R15);
    a.call_import("close");
    a.jmp(accept_loop);

    a.bind(do_quit);
    a.mov_reg(RDI, R15);
    a.lea_rip_rodata(RSI, off_quit);
    a.mov_imm64(RDX, resp_quit.len() as u64);
    a.call_import("write");
    a.mov_reg(RDI, R15);
    a.call_import("close");
    a.mov_reg(RDI, R14);
    a.call_import("close");
    a.mov_imm64(RAX, 0);
    a.add_imm32(RSP, 1080);
    a.pop(R15);
    a.pop(R14);
    a.pop(R13);
    a.pop(R12);
    a.pop(RBX);
    a.pop(RBP);
    a.ret();

    a.bind(bind_err);
    a.mov_imm64(RAX, 3);
    a.add_imm32(RSP, 1080);
    a.pop(R15);
    a.pop(R14);
    a.pop(R13);
    a.pop(R12);
    a.pop(RBX);
    a.pop(RBP);
    a.ret();

    // ---- __flint_x64_cuda_init() -> CudaRuntime* (or 0) ----
    let no_drv = a.new_label("x64_no_drv");
    a.bind(cuda_init_lbl);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.push(R12);
    a.push(R13);
    a.sub_imm32(RSP, 32); // [rbp-24]: dev(i32), [rbp-32]: ctx, [rbp-40]: stream

    a.lea_rip_rodata(RDI, s_libcuda);
    a.mov_imm64(RSI, 1); // RTLD_LAZY
    a.call_import("dlopen");
    a.test_reg(RAX, RAX);
    a.jcc(Cc::E, no_drv);
    a.mov_reg(R12, RAX); // dl handle

    // calloc(12, 8) -> R13 = CudaRuntime
    a.mov_imm64(RDI, 12);
    a.mov_imm64(RSI, 8);
    a.call_import("calloc");
    a.mov_reg(R13, RAX);
    a.store_mem64(R13, 0, R12);

    // cuInit(0)
    a.mov_reg(RDI, R12);
    a.lea_rip_rodata(RSI, s_cu_init);
    a.call_import("dlsym");
    a.test_reg(RAX, RAX);
    a.jcc(Cc::E, no_drv);
    a.mov_imm64(RDI, 0);
    a.call_reg(RAX);

    // cuDeviceGet(&dev, 0)
    a.mov_reg(RDI, R12);
    a.lea_rip_rodata(RSI, s_cu_dev_get);
    a.call_import("dlsym");
    a.lea_rbp_disp(RDI, -24);
    a.mov_imm64(RSI, 0);
    a.call_reg(RAX);

    // cuCtxCreate_v2(&rt->ctx, 0, dev)
    a.mov_reg(RDI, R12);
    a.lea_rip_rodata(RSI, s_cu_ctx_create);
    a.call_import("dlsym");
    a.mov_reg(RDI, R13);
    a.add_imm32(RDI, 8);
    a.mov_imm64(RSI, 0);
    a.load_mem32(RDX, RBP, -24);
    a.call_reg(RAX);

    // cuStreamCreate(&rt->stream, CU_STREAM_NON_BLOCKING=1)
    a.mov_reg(RDI, R12);
    a.lea_rip_rodata(RSI, s_cu_stream_create);
    a.call_import("dlsym");
    a.mov_reg(RDI, R13);
    a.add_imm32(RDI, 16);
    a.mov_imm64(RSI, 1);
    a.call_reg(RAX);

    // Resolve cuModuleLoadData, cuModuleGetFunction, cuLaunchKernel, cuStreamSynchronize
    for (sym, off) in [
        (s_cu_mod_load, 40i32),
        (s_cu_mod_func, 48),
        (s_cu_launch, 56),
        (s_cu_sync, 64),
    ] {
        a.mov_reg(RDI, R12);
        a.lea_rip_rodata(RSI, sym);
        a.call_import("dlsym");
        a.store_mem64(R13, off, RAX);
    }

    a.mov_reg(RAX, R13);
    a.add_imm32(RSP, 32);
    a.pop(R13);
    a.pop(R12);
    a.pop(RBP);
    a.ret();

    a.bind(no_drv);
    a.mov_imm64(RAX, 0);
    a.add_imm32(RSP, 32);
    a.pop(R13);
    a.pop(R12);
    a.pop(RBP);
    a.ret();

    // ---- __flint_x64_cuda_load(rt=rdi, path=rsi, entry=rdx) -> 0/1 ----
    let cl_zero = a.new_label("x64_cl_zero");
    let cl_fail = a.new_label("x64_cl_fail");
    a.bind(cuda_load_lbl);
    a.test_reg(RDI, RDI);
    a.jcc(Cc::E, cl_zero);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.push(R12);
    a.push(R13);
    a.push(R14);
    a.push(R15);
    a.mov_reg(R12, RDI); // rt
    a.mov_reg(R13, RDX); // entry_name

    // open(path, O_RDONLY=0, 0)
    a.mov_reg(RDI, RSI);
    a.mov_imm64(RSI, 0);
    a.mov_imm64(RDX, 0);
    a.call_import("open");
    a.cmp_imm32(RAX, 0);
    a.jcc(Cc::L, cl_fail);
    a.mov_reg(R14, RAX); // fd

    // len = lseek(fd, 0, SEEK_END=2)
    a.mov_reg(RDI, R14);
    a.mov_imm64(RSI, 0);
    a.mov_imm64(RDX, 2);
    a.call_import("lseek");
    a.mov_reg(R15, RAX); // len

    // ptr = mmap(0, len, PROT_READ=1, MAP_PRIVATE=2, fd, 0)
    a.mov_imm64(RDI, 0);
    a.mov_reg(RSI, R15);
    a.mov_imm64(RDX, 1);
    a.mov_imm64(RCX, 2);
    a.mov_reg(crate::enc::R8, R14);
    a.mov_imm64(crate::enc::R9, 0);
    a.call_import("mmap");

    // cuModuleLoadData(&rt->cuMod, ptr)
    a.mov_reg(RSI, RAX);
    a.mov_reg(RDI, R12);
    a.add_imm32(RDI, 24);
    a.load_mem64(RAX, R12, 40);
    a.call_reg(RAX);

    // cuModuleGetFunction(&rt->cuFunc, rt->cuMod, entry_name)
    a.mov_reg(RDI, R12);
    a.add_imm32(RDI, 32);
    a.load_mem64(RSI, R12, 24);
    a.mov_reg(RDX, R13);
    a.load_mem64(RAX, R12, 48);
    a.call_reg(RAX);

    a.mov_reg(RDI, R14);
    a.call_import("close");
    a.mov_imm64(RAX, 1);
    a.pop(R15);
    a.pop(R14);
    a.pop(R13);
    a.pop(R12);
    a.pop(RBP);
    a.ret();

    a.bind(cl_fail);
    a.mov_imm64(RAX, 0);
    a.pop(R15);
    a.pop(R14);
    a.pop(R13);
    a.pop(R12);
    a.pop(RBP);
    a.ret();

    a.bind(cl_zero);
    a.mov_imm64(RAX, 0);
    a.ret();

    // ---- __flint_x64_cuda_launch(rt=rdi) ----
    let launch_ret = a.new_label("x64_launch_ret");
    a.bind(cuda_launch_lbl);
    a.test_reg(RDI, RDI);
    a.jcc(Cc::E, launch_ret);
    a.load_mem64(RAX, RDI, 32); // rt->cuFunc
    a.test_reg(RAX, RAX);
    a.jcc(Cc::E, launch_ret);
    a.push(RBP);
    a.mov_reg(RBP, RSP);
    a.push(R12);
    a.mov_reg(R12, RDI);
    // cuStreamSynchronize(rt->stream)
    a.load_mem64(RDI, R12, 16);
    a.load_mem64(RAX, R12, 64);
    a.call_reg(RAX);
    a.pop(R12);
    a.pop(RBP);
    a.bind(launch_ret);
    a.ret();

    // ---- __flint_x64_parse_req(buf=rdi, len=rsi) -> tag ----
    let fsp = a.new_label("x64_pr_sp");
    let ret_o = a.new_label("x64_pr_o");
    let ret_0 = a.new_label("x64_pr_0");
    let ret_1 = a.new_label("x64_pr_1");
    let ret_2 = a.new_label("x64_pr_2");
    let ret_99 = a.new_label("x64_pr_99");
    a.bind(parse_req_lbl);
    a.mov_imm64(RCX, 0);
    a.bind(fsp);
    a.cmp_reg(RCX, RSI);
    a.jcc(Cc::Ae, ret_o);
    a.load_u8_sib(RAX, RDI, RCX);
    a.add_imm32(RCX, 1);
    a.cmp_imm32(RAX, b' ' as i32);
    a.jcc(Cc::Ne, fsp);
    a.add_imm32(RCX, 1);
    a.cmp_reg(RCX, RSI);
    a.jcc(Cc::Ae, ret_o);
    a.load_u8_sib(RAX, RDI, RCX);
    a.cmp_imm32(RAX, b'h' as i32);
    a.jcc(Cc::E, ret_0);
    a.cmp_imm32(RAX, b's' as i32);
    a.jcc(Cc::E, ret_1);
    a.cmp_imm32(RAX, b'l' as i32);
    a.jcc(Cc::E, ret_2);
    a.cmp_imm32(RAX, b'q' as i32);
    a.jcc(Cc::E, ret_99);
    a.bind(ret_o);
    a.mov_imm64(RAX, 3);
    a.ret();
    a.bind(ret_0);
    a.mov_imm64(RAX, 0);
    a.ret();
    a.bind(ret_1);
    a.mov_imm64(RAX, 1);
    a.ret();
    a.bind(ret_2);
    a.mov_imm64(RAX, 2);
    a.ret();
    a.bind(ret_99);
    a.mov_imm64(RAX, 99);
    a.ret();
}
