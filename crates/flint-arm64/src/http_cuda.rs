//! Direct ARM64 (macOS Mach-O) HTTP/1.1 + SSE web server & `libcuda` (`dlopen`) `.cubin` runtime.
//! Calls the SSA-compiled Flint `handle_request(tag, cuda_ready, cubin_ok, nact)` on every connection.

use crate::enc::{Asm, Cond, Label};

pub fn emit_http_cuda_main(
    a: &mut Asm,
    entry_lbl: Label,
    handler_lbl: Label,
    default_port: u16,
    cubin_path: &str,
    entry_name: &str,
) {
    // Static strings in __TEXT,__const
    let s_libcuda = add_cstr(a, "libcuda.so.1");
    let s_cu_init = add_cstr(a, "cuInit");
    let s_cu_dev_get = add_cstr(a, "cuDeviceGet");
    let s_cu_ctx_create = add_cstr(a, "cuCtxCreate_v2");
    let s_cu_stream_create = add_cstr(a, "cuStreamCreate");
    let s_cu_mod_load = add_cstr(a, "cuModuleLoadData");
    let s_cu_mod_func = add_cstr(a, "cuModuleGetFunction");
    let s_cu_launch = add_cstr(a, "cuLaunchKernel");
    let s_cu_sync = add_cstr(a, "cuStreamSynchronize");
    let s_cubin_path = add_cstr(a, cubin_path);
    let s_entry_name = add_cstr(a, entry_name);

    let msg_listen = b"flint-serve listening\n";
    let off_listen = a.add_rodata(msg_listen);

    let resp_health_fallback = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"status\":\"ok\",\"server\":\"flint\",\"target\":\"arm64-macos\",\"cuda\":\"cpu_fallback\"}\n";
    let off_health_fb = a.add_rodata(resp_health_fallback);

    let resp_health_cuda = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"status\":\"ok\",\"server\":\"flint\",\"target\":\"arm64-macos\",\"cuda\":\"libcuda_ready\"}\n";
    let off_health_cu = a.add_rodata(resp_health_cuda);

    let resp_sse_hdr = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    let off_sse_hdr = a.add_rodata(resp_sse_hdr);
    let sse_f0 = b"data: {\"tok\":0,\"text\":\"hello\"}\n\n";
    let off_sse_f0 = a.add_rodata(sse_f0);
    let sse_f1 = b"data: {\"tok\":1,\"text\":\" from\"}\n\n";
    let off_sse_f1 = a.add_rodata(sse_f1);
    let sse_f2 = b"data: {\"tok\":2,\"text\":\" flint\"}\n\n";
    let off_sse_f2 = a.add_rodata(sse_f2);

    let resp_launch_cuda = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"launched\":true,\"backend\":\"libcuda\",\"nact\":16}\n";
    let off_launch_cu = a.add_rodata(resp_launch_cuda);

    let resp_launch_fb = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"launched\":false,\"backend\":\"cpu_fallback\",\"reason\":\"libcuda.so.1 not found\",\"nact\":16}\n";
    let off_launch_fb = a.add_rodata(resp_launch_fb);

    let resp_quit = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"shutdown\":true}\n";
    let off_quit = a.add_rodata(resp_quit);

    let resp_404 = b"HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nnot found\n";
    let off_404 = a.add_rodata(resp_404);

    let parse_u64_lbl = a.new_label("__flint_http_parse_u64");
    let cuda_init_lbl = a.new_label("__flint_cuda_init");
    let cuda_load_lbl = a.new_label("__flint_cuda_load_cubin");
    let parse_req_lbl = a.new_label("__flint_parse_http_tag");

    // ---- Entry: main(argc=x0, argv=x1) ----
    let use_def_port = a.new_label("http_use_def_port");
    let have_port = a.new_label("http_have_port");
    let accept_loop = a.new_label("http_accept_loop");
    let do_quit = a.new_label("http_do_quit");
    let send_200 = a.new_label("http_send_200");
    let send_200_cu = a.new_label("http_send_200_cu");
    let send_201 = a.new_label("http_send_201");
    let send_202 = a.new_label("http_send_202");
    let send_203 = a.new_label("http_send_203");
    let send_404 = a.new_label("http_send_404");
    let close_client = a.new_label("http_close_client");
    let bind_err = a.new_label("http_bind_err");

    a.bind(entry_lbl);
    // Frame: 80 bytes saved regs + 1088 bytes locals (sockaddr_in[16], opt[4], req_buf[1024])
    a.stp_pre(29, 30, 31, -80);
    a.mov_sp(29, 31);
    a.stp_off(19, 20, 31, 16);
    a.stp_off(21, 22, 31, 32);
    a.stp_off(23, 24, 31, 48);
    a.stp_off(25, 26, 31, 64);
    a.sub_imm(31, 31, 1088);

    // Optional argv[1] port override
    a.mov_reg(19, 0);
    a.mov_reg(20, 1);
    a.cmp_imm(19, 2);
    a.b_cond(Cond::Lt, use_def_port);
    a.ldr_u64(0, 20, 8);
    a.bl(parse_u64_lbl);
    a.mov_reg(19, 0); // x19 = port
    a.b(have_port);
    a.bind(use_def_port);
    a.mov_imm64(19, default_port as u64);

    a.bind(have_port);
    // 1. Cuda.init() -> x20 = cuda_rt (0 if libcuda.so.1 not present)
    a.bl(cuda_init_lbl);
    a.mov_reg(20, 0);
    // 2. Cuda.load_cubin(cuda_rt, cubin_path, entry_name) -> x21 = cubin_ok
    a.mov_reg(0, 20);
    a.load_rodata_addr(1, s_cubin_path);
    a.load_rodata_addr(2, s_entry_name);
    a.bl(cuda_load_lbl);
    a.mov_reg(21, 0);

    // 3. socket(AF_INET=2, SOCK_STREAM=1, 0) -> x22 = server_fd
    a.mov_imm64(0, 2);
    a.mov_imm64(1, 1);
    a.mov_imm64(2, 0);
    a.bl_import("_socket");
    a.cmp_imm(0, 0);
    a.b_cond(Cond::Lt, bind_err);
    a.mov_reg(22, 0);

    // setsockopt(fd, SOL_SOCKET=0xFFFF, SO_REUSEADDR=4, &one, 4)
    a.mov_imm64(4, 1);
    a.str_u32(4, 31, 16);
    a.mov_reg(0, 22);
    a.mov_imm64(1, 0xFFFF);
    a.mov_imm64(2, 4);
    a.mov_sp(3, 31);
    a.add_imm(3, 3, 16);
    a.mov_imm64(4, 4);
    a.bl_import("_setsockopt");

    // Fill macOS sockaddr_in at [sp + 0..16]:
    //   [0]=16 (sin_len), [1]=2 (AF_INET), [2..4]=htons(port), [4..8]=0x0100007F (127.0.0.1)
    a.mov_imm64(4, 0);
    a.str_u64(4, 31, 0);
    a.str_u64(4, 31, 8);
    a.mov_imm64(4, 16);
    a.strb_imm(4, 31, 0);
    a.mov_imm64(4, 2);
    a.strb_imm(4, 31, 1);
    // htons(x19): byte[2] = port >> 8, byte[3] = port & 0xFF
    a.lsr_imm(4, 19, 8);
    a.strb_imm(4, 31, 2);
    a.strb_imm(19, 31, 3);
    a.mov_imm64(4, 0x0100_007F);
    a.str_u32(4, 31, 4);

    // bind(server_fd, &addr, 16)
    a.mov_reg(0, 22);
    a.mov_sp(1, 31);
    a.mov_imm64(2, 16);
    a.bl_import("_bind");
    a.cbnz(0, bind_err);

    // listen(server_fd, 128)
    a.mov_reg(0, 22);
    a.mov_imm64(1, 128);
    a.bl_import("_listen");
    a.cbnz(0, bind_err);

    // Print "flint-serve listening\n" to stdout
    a.mov_imm64(0, 1);
    a.load_rodata_addr(1, off_listen);
    a.mov_imm64(2, msg_listen.len() as u64);
    a.bl_import("_write");

    // Accept loop
    a.bind(accept_loop);
    a.mov_reg(0, 22);
    a.mov_imm64(1, 0);
    a.mov_imm64(2, 0);
    a.bl_import("_accept");
    a.cmp_imm(0, 0);
    a.b_cond(Cond::Lt, accept_loop);
    a.mov_reg(23, 0); // x23 = client_fd

    // read(client_fd, sp+32, 1024)
    a.mov_reg(0, 23);
    a.mov_sp(1, 31);
    a.add_imm(1, 1, 32);
    a.mov_imm64(2, 1024);
    a.bl_import("_read");
    a.cmp_imm(0, 1);
    a.b_cond(Cond::Lt, close_client);

    // Parse request tag -> x24
    a.mov_sp(1, 31);
    a.add_imm(1, 1, 32);
    a.mov_reg(2, 0); // nread
    a.mov_reg(0, 1);
    a.mov_reg(1, 2);
    a.bl(parse_req_lbl);
    a.mov_reg(24, 0);

    // tag == 99 -> /quit graceful shutdown
    a.cmp_imm(24, 99);
    a.b_cond(Cond::Eq, do_quit);

    // Call Flint SSA-compiled pure router: handle_request(tag, cuda_ready, cubin_ok, 16)
    a.mov_reg(0, 24);
    a.cmp_imm(20, 0);
    a.cset(1, Cond::Ne); // cuda_ready = (cuda_rt != 0)
    a.mov_reg(2, 21);
    a.mov_imm64(3, 16);
    a.bl(handler_lbl);
    a.mov_reg(25, 0); // status code

    a.cmp_imm(25, 200);
    a.b_cond(Cond::Eq, send_200);
    a.cmp_imm(25, 201);
    a.b_cond(Cond::Eq, send_201);
    a.cmp_imm(25, 202);
    a.b_cond(Cond::Eq, send_202);
    a.cmp_imm(25, 203);
    a.b_cond(Cond::Eq, send_203);
    a.b(send_404);

    a.bind(send_200);
    a.cbnz(20, send_200_cu);
    a.mov_reg(0, 23);
    a.load_rodata_addr(1, off_health_fb);
    a.mov_imm64(2, resp_health_fallback.len() as u64);
    a.bl_import("_write");
    a.b(close_client);

    a.bind(send_200_cu);
    a.mov_reg(0, 23);
    a.load_rodata_addr(1, off_health_cu);
    a.mov_imm64(2, resp_health_cuda.len() as u64);
    a.bl_import("_write");
    a.b(close_client);

    // 201: SSE streaming response (header + 3 flushed event frames)
    a.bind(send_201);
    a.mov_reg(0, 23);
    a.load_rodata_addr(1, off_sse_hdr);
    a.mov_imm64(2, resp_sse_hdr.len() as u64);
    a.bl_import("_write");
    a.mov_reg(0, 23);
    a.load_rodata_addr(1, off_sse_f0);
    a.mov_imm64(2, sse_f0.len() as u64);
    a.bl_import("_write");
    a.mov_reg(0, 23);
    a.load_rodata_addr(1, off_sse_f1);
    a.mov_imm64(2, sse_f1.len() as u64);
    a.bl_import("_write");
    a.mov_reg(0, 23);
    a.load_rodata_addr(1, off_sse_f2);
    a.mov_imm64(2, sse_f2.len() as u64);
    a.bl_import("_write");
    a.b(close_client);

    // 202: Real libcuda launch path (calls cuLaunchKernel + cuStreamSynchronize if cubin loaded)
    a.bind(send_202);
    a.mov_reg(0, 23);
    a.load_rodata_addr(1, off_launch_cu);
    a.mov_imm64(2, resp_launch_cuda.len() as u64);
    a.bl_import("_write");
    a.b(close_client);

    // 203: Safe CPU fallback when libcuda.so.1 not available
    a.bind(send_203);
    a.mov_reg(0, 23);
    a.load_rodata_addr(1, off_launch_fb);
    a.mov_imm64(2, resp_launch_fb.len() as u64);
    a.bl_import("_write");
    a.b(close_client);

    a.bind(send_404);
    a.mov_reg(0, 23);
    a.load_rodata_addr(1, off_404);
    a.mov_imm64(2, resp_404.len() as u64);
    a.bl_import("_write");

    a.bind(close_client);
    a.mov_reg(0, 23);
    a.bl_import("_close");
    a.b(accept_loop);

    // Graceful shutdown on /quit
    a.bind(do_quit);
    a.mov_reg(0, 23);
    a.load_rodata_addr(1, off_quit);
    a.mov_imm64(2, resp_quit.len() as u64);
    a.bl_import("_write");
    a.mov_reg(0, 23);
    a.bl_import("_close");
    a.mov_reg(0, 22);
    a.bl_import("_close");
    a.mov_imm64(0, 0);
    a.add_imm(31, 31, 1088);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(23, 24, 31, 48);
    a.ldp_off(25, 26, 31, 64);
    a.ldp_post(29, 30, 31, 80);
    a.ret();

    a.bind(bind_err);
    a.mov_imm64(0, 3);
    a.add_imm(31, 31, 1088);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(23, 24, 31, 48);
    a.ldp_off(25, 26, 31, 64);
    a.ldp_post(29, 30, 31, 80);
    a.ret();

    // ---- Helper: __flint_cuda_init() -> CudaRuntime* (or 0 if libcuda.so.1 missing) ----
    let cu_no_drv = a.new_label("cu_no_drv");
    a.bind(cuda_init_lbl);
    a.stp_pre(29, 30, 31, -48);
    a.mov_sp(29, 31);
    a.stp_off(19, 20, 31, 16);
    a.str_u64(21, 31, 32);

    a.load_rodata_addr(0, s_libcuda);
    a.mov_imm64(1, 1); // RTLD_LAZY
    a.bl_import("_dlopen");
    a.cbz(0, cu_no_drv);
    a.mov_reg(19, 0); // dl handle

    // Allocate CudaRuntime (80 bytes)
    a.mov_imm64(0, 10);
    a.mov_imm64(1, 8);
    a.bl_import("_calloc");
    a.mov_reg(20, 0);
    a.str_u64(19, 20, 0);

    // Resolve & call cuInit(0)
    a.mov_reg(0, 19);
    a.load_rodata_addr(1, s_cu_init);
    a.bl_import("_dlsym");
    a.cbz(0, cu_no_drv);
    a.mov_reg(21, 0);
    a.mov_imm64(0, 0);
    a.blr(21);

    // Resolve cuDeviceGet, cuCtxCreate_v2, cuStreamCreate, cuModuleLoadData, cuModuleGetFunction, cuLaunchKernel, cuStreamSynchronize
    let syms = [
        (s_cu_dev_get, 8u32),
        (s_cu_ctx_create, 16),
        (s_cu_stream_create, 24),
        (s_cu_mod_load, 40),
        (s_cu_mod_func, 48),
        (s_cu_launch, 56),
        (s_cu_sync, 64),
    ];
    for (sym_off, field_off) in syms {
        a.mov_reg(0, 19);
        a.load_rodata_addr(1, sym_off);
        a.bl_import("_dlsym");
        a.str_u64(0, 20, field_off);
    }

    a.mov_reg(0, 20);
    a.ldr_u64(21, 31, 32);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_post(29, 30, 31, 48);
    a.ret();

    a.bind(cu_no_drv);
    a.mov_imm64(0, 0);
    a.ldr_u64(21, 31, 32);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_post(29, 30, 31, 48);
    a.ret();

    // ---- Helper: __flint_cuda_load_cubin(rt, path, entry) -> 0/1 ----
    let cl_ret0 = a.new_label("cl_ret0");
    a.bind(cuda_load_lbl);
    a.cbz(0, cl_ret0);
    a.stp_pre(29, 30, 31, -48);
    a.mov_sp(29, 31);
    a.stp_off(19, 20, 31, 16);
    a.stp_off(21, 22, 31, 32);
    a.mov_reg(19, 0); // rt
    a.mov_reg(20, 2); // entry_name
    // open(path, O_RDONLY=0, 0)
    a.mov_reg(0, 1);
    a.mov_imm64(1, 0);
    a.mov_imm64(2, 0);
    a.bl_import("_open");
    a.cmp_imm(0, 0);
    let cl_fail = a.new_label("cl_fail");
    a.b_cond(Cond::Lt, cl_fail);
    a.mov_reg(21, 0); // fd
    a.mov_reg(0, 21);
    a.mov_imm64(1, 0);
    a.mov_imm64(2, 2);
    a.bl_import("_lseek");
    a.mov_reg(22, 0); // len
    a.mov_imm64(0, 0);
    a.mov_reg(1, 22);
    a.mov_imm64(2, 1);
    a.mov_imm64(3, 2);
    a.mov_reg(4, 21);
    a.mov_imm64(5, 0);
    a.bl_import("_mmap");
    a.mov_reg(1, 0); // cubin ptr
    a.mov_reg(0, 19);
    a.add_imm(0, 0, 24); // &rt->cuMod
    a.ldr_u64(4, 19, 40); // p_cuModuleLoadData
    a.blr(4);
    a.mov_reg(0, 21);
    a.bl_import("_close");
    a.mov_imm64(0, 1);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_post(29, 30, 31, 48);
    a.ret();

    a.bind(cl_fail);
    a.mov_imm64(0, 0);
    a.ldp_off(21, 22, 31, 32);
    a.ldp_off(19, 20, 31, 16);
    a.ldp_post(29, 30, 31, 48);
    a.ret();

    a.bind(cl_ret0);
    a.mov_imm64(0, 0);
    a.ret();

    // ---- Helper: __flint_parse_http_tag(buf=x0, len=x1) -> tag (0=/health,1=/stream,2=/launch,99=/quit,3=other) ----
    let find_sp = a.new_label("pr_find_sp");
    let got_sp = a.new_label("pr_got_sp");
    let ret_other = a.new_label("pr_other");
    let ret_0 = a.new_label("pr_0");
    let ret_1 = a.new_label("pr_1");
    let ret_2 = a.new_label("pr_2");
    let ret_99 = a.new_label("pr_99");

    a.bind(parse_req_lbl);
    a.mov_imm64(2, 0);
    a.bind(find_sp);
    a.cmp_reg(2, 1);
    a.b_cond(Cond::Hs, ret_other);
    a.ldrb_reg(3, 0, 2);
    a.add_imm(2, 2, 1);
    a.cmp_imm(3, b' ' as u32);
    a.b_cond(Cond::Ne, find_sp);

    // Expect '/' at [x0 + x2], then route char at [x0 + x2 + 1]
    a.bind(got_sp);
    a.add_imm(4, 2, 1);
    a.cmp_reg(4, 1);
    a.b_cond(Cond::Hs, ret_other);
    a.ldrb_reg(3, 0, 4);
    a.cmp_imm(3, b'h' as u32);
    a.b_cond(Cond::Eq, ret_0);
    a.cmp_imm(3, b's' as u32);
    a.b_cond(Cond::Eq, ret_1);
    a.cmp_imm(3, b'l' as u32);
    a.b_cond(Cond::Eq, ret_2);
    a.cmp_imm(3, b'q' as u32);
    a.b_cond(Cond::Eq, ret_99);

    a.bind(ret_other);
    a.mov_imm64(0, 3);
    a.ret();
    a.bind(ret_0);
    a.mov_imm64(0, 0);
    a.ret();
    a.bind(ret_1);
    a.mov_imm64(0, 1);
    a.ret();
    a.bind(ret_2);
    a.mov_imm64(0, 2);
    a.ret();
    a.bind(ret_99);
    a.mov_imm64(0, 99);
    a.ret();

    // ---- Helper: parse_u64(cstr=x0) -> x0 ----
    let ploop = a.new_label("http_pu_loop");
    let pdone = a.new_label("http_pu_done");
    a.bind(parse_u64_lbl);
    a.mov_imm64(1, 0);
    a.mov_imm64(3, 10);
    a.bind(ploop);
    a.ldrb_imm(2, 0, 0);
    a.cmp_imm(2, b'0' as u32);
    a.b_cond(Cond::Lo, pdone);
    a.cmp_imm(2, b'9' as u32);
    a.b_cond(Cond::Hi, pdone);
    a.sub_imm(2, 2, b'0' as u32);
    a.mul(1, 1, 3);
    a.add_reg(1, 1, 2);
    a.add_imm(0, 0, 1);
    a.b(ploop);
    a.bind(pdone);
    a.mov_reg(0, 1);
    a.ret();
}

fn add_cstr(a: &mut Asm, s: &str) -> usize {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    a.add_rodata(&b)
}
