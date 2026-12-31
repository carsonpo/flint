//! Live End-to-End Verification Suite for Production Desktop Shell FFI:
//! 1. Live C Callback (`qsort`) passing a Flint `extern "C"` comparator function pointer directly to libc `qsort`
//! 2. Live macOS CoreGraphics HFA `CGRect` Struct-By-Value (`@link(framework = "CoreGraphics")`, `CGRectInset` & `CGRectUnion`)
//! 3. Live macOS Objective-C Runtime (`@link(framework = "Foundation")`, `NSString` + dynamic `objc_allocateClassPair`/`class_addMethod`/`objc_msgSend` with both scalar and HFA `CGRect` callbacks!)
//! 4. Full AAPCS64 + SysV AMD64 struct-by-value matrix (HFA `f64`/`f32`, small `<= 16 B` int/mixed, large `> 16 B` non-HFA sret) + Linux ELF64 `DT_NEEDED` verification

use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::parse;
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

fn run_arm64_test_prog(tag: &str, src: &str) -> Vec<u8> {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));
    let arm_t = TargetConfig::arm64();
    let checked = check_for_target(&prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    let ssa = lower_to_ssa_with_tests_for_target(&prog, &checked, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    let art = compile_ssa_arm64(&ssa, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let bin_path = std::env::temp_dir().join(format!("flint_ffi_{tag}_arm64_{}", std::process::id()));
    std::fs::write(&bin_path, &art.binary).expect("write arm64 binary");
    std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&bin_path).output().expect("execute arm64 binary");
    let _ = std::fs::remove_file(&bin_path);
    assert!(
        out.status.success(),
        "[{tag}] ARM64 live execution failed (exit {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    art.binary
}

fn build_and_verify_x86_64_elf(tag: &str, src: &str) -> Vec<u8> {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let checked = check_for_target(&prog, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa = lower_to_ssa_with_tests_for_target(&prog, &checked, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art = compile_ssa_x86_64(&ssa)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    assert_eq!(&art.binary[0..4], b"\x7FELF", "[{tag}] invalid ELF magic");
    assert_eq!(art.binary[4], 2, "[{tag}] expected ELF64");
    assert_eq!(
        u16::from_le_bytes([art.binary[18], art.binary[19]]),
        62,
        "[{tag}] expected EM_X86_64"
    );
    assert!(art.code_bytes > 0, "[{tag}] x86_64 code empty");

    let elf_path = std::env::temp_dir().join(format!("flint_ffi_{tag}_x64_{}.elf", std::process::id()));
    std::fs::write(&elf_path, &art.binary).expect("write x64 elf");
    if let Ok(dis) = Command::new("objdump")
        .args(["-d", "--arch-name=x86-64", elf_path.to_str().unwrap()])
        .output()
    {
        if dis.status.success() {
            let txt = String::from_utf8_lossy(&dis.stdout);
            assert!(
                !txt.contains("<unknown>") && !txt.contains("(bad)"),
                "[{tag}] invalid x86-64 instruction in disassembly:\n{txt}"
            );
        }
    }
    let _ = std::fs::remove_file(&elf_path);
    art.binary
}

#[test]
fn desktop_ffi_1_live_c_callback_qsort_arm64_and_x86_64() {
    let src = r#"
extern "C" fn qsort(
    base: u64,
    nmemb: usize,
    size: usize,
    compar: extern "C" fn(u64, u64) -> i32,
) with { Ffi }

@link_name("qsort")
extern "C" fn qsort_raw(base: u64, nmemb: usize, size: usize, compar: FnPtr) with { Ffi }

extern "C" fn cmp_i64_asc(a: u64, b: u64) -> i32 with { Ffi } {
    let va = Ffi.read_i64(a)
    let vb = Ffi.read_i64(b)
    if va < vb {
        -1 as i32
    } else if va > vb {
        1 as i32
    } else {
        0 as i32
    }
}

@export
fn cmp_i64_desc(a: u64, b: u64) -> i32 with { Ffi } {
    let va = Ffi.read_i64(a)
    let vb = Ffi.read_i64(b)
    if va > vb {
        -1 as i32
    } else if va < vb {
        1 as i32
    } else {
        0 as i32
    }
}

test "live libc qsort with Flint C callbacks (ascending and descending)" {
    provide { Alloc, Ffi } {
        let mut xs = Buf<i64>::new()
        defer { xs.free() }
        xs.push(42)
        xs.push(-17)
        xs.push(0)
        xs.push(999999)
        xs.push(-100000)
        xs.push(7)
        xs.push(42)
        xs.push(-1)

        // Pass Flint `extern "C" fn` directly to libc `qsort`!
        let p = Ffi.buf_ptr(xs)
        qsort(p, xs.len, 8, cmp_i64_asc)

        check xs.len == 8
        if xs.len >= 8 {
            let i0: usize = 0
            let i1: usize = 1
            let i2: usize = 2
            let i3: usize = 3
            let i4: usize = 4
            let i5: usize = 5
            let i6: usize = 6
            let i7: usize = 7
            check xs[i0] == -100000
            check xs[i1] == -17
            check xs[i2] == -1
            check xs[i3] == 0
            check xs[i4] == 7
            check xs[i5] == 42
            check xs[i6] == 42
            check xs[i7] == 999999
        }

        // Also test passing `@export fn` via `FnPtr` parameter!
        let desc_ptr: FnPtr = cmp_i64_desc
        qsort_raw(Ffi.buf_ptr(xs), xs.len, 8, desc_ptr)
        if xs.len >= 8 {
            let i0: usize = 0
            let i1: usize = 1
            let i2: usize = 2
            let i3: usize = 3
            let i4: usize = 4
            let i5: usize = 5
            let i6: usize = 6
            let i7: usize = 7
            check xs[i0] == 999999
            check xs[i1] == 42
            check xs[i2] == 42
            check xs[i3] == 7
            check xs[i4] == 0
            check xs[i5] == -1
            check xs[i6] == -17
            check xs[i7] == -100000
        }
    }
}
"#;

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    run_arm64_test_prog("qsort_cb", src);

    let x64_elf = build_and_verify_x86_64_elf("qsort_cb", src);
    // Verify `qsort` dynamic import is present in ELF64
    assert!(
        x64_elf.windows(5).any(|w| w == b"qsort"),
        "missing `qsort` import in x86-64 ELF64"
    );
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn desktop_ffi_2_live_macos_coregraphics_hfa_cgrect() {
    let src = r#"
@cfg(macos)
@link(framework = "CoreGraphics")

struct CGPoint {
    x: f64,
    y: f64,
}

struct CGSize {
    w: f64,
    h: f64,
}

struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

extern "C" fn CGRectInset(rect: CGRect, dx: f64, dy: f64) -> CGRect with { Ffi }
extern "C" fn CGRectUnion(r1: CGRect, r2: CGRect) -> CGRect with { Ffi }
extern "C" fn CGRectContainsPoint(rect: CGRect, pt: CGPoint) -> u8 with { Ffi }

test "live Apple CoreGraphics CGRectInset, CGRectUnion, CGRectContainsPoint HFA d0..d7" {
    provide { Ffi } {
        let r = CGRect {
            origin: CGPoint { x: 10.0, y: 20.0 },
            size: CGSize { w: 100.0, h: 60.0 },
        }

        // CGRectInset: passes 4x f64 HFA in d0..d3, dx in d4, dy in d5; returns 4x f64 HFA in d0..d3!
        let inset = CGRectInset(r, 5.0, 12.5)
        check inset.origin.x == 15.0
        check inset.origin.y == 32.5
        check inset.size.w == 90.0
        check inset.size.h == 35.0

        // CGRectUnion: passes r1 in d0..d3 AND r2 in d4..d7 (all 8 FP arg regs!); returns 4x f64 HFA in d0..d3!
        let r2 = CGRect {
            origin: CGPoint { x: 50.0, y: -10.0 },
            size: CGSize { w: 200.0, h: 40.0 },
        }
        let u = CGRectUnion(r, r2)
        // x: min(10, 50) = 10, max(110, 250) = 250 -> w = 240
        // y: min(20, -10) = -10, max(80, 30) = 80 -> h = 90
        check u.origin.x == 10.0
        check u.origin.y == -10.0
        check u.size.w == 240.0
        check u.size.h == 90.0

        // CGRectContainsPoint: passes CGRect in d0..d3 + CGPoint in d4..d5 -> bool u8 in w0!
        let inside = CGRectContainsPoint(u, CGPoint { x: 100.0, y: 0.0 })
        let outside = CGRectContainsPoint(u, CGPoint { x: 500.0, y: 0.0 })
        check inside == 1
        check outside == 0

        // Also call CGRectInset indirectly via typed `extern "C" fn` pointer (`CallIndirectC`)!
        let inset_fp = CGRectInset as extern "C" fn(CGRect, f64, f64) -> CGRect
        let inset2 = inset_fp(inset, -5.0, -2.5)
        check inset2.origin.x == 10.0
        check inset2.origin.y == 30.0
        check inset2.size.w == 100.0
        check inset2.size.h == 40.0
    }
}
"#;

    let bin = run_arm64_test_prog("cgrect_hfa", src);
    // Verify LC_LOAD_DYLIB for CoreGraphics framework was emitted in Mach-O
    let fw_path = b"/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics";
    assert!(
        bin.windows(fw_path.len()).any(|w| w == fw_path),
        "missing CoreGraphics LC_LOAD_DYLIB in Mach-O binary"
    );
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn desktop_ffi_3_live_macos_objc_runtime_and_dynamic_class_callbacks() {
    let src = r#"
@cfg(macos)
@link(framework = "Foundation")
@link(lib = "objc")

struct CGPoint {
    x: f64,
    y: f64,
}

struct CGSize {
    w: f64,
    h: f64,
}

struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

extern "C" fn objc_getClass(name: u64) -> u64 with { Ffi }
extern "C" fn sel_registerName(name: u64) -> u64 with { Ffi }
extern "C" fn objc_msgSend(obj: u64, sel: u64) -> u64 with { Ffi }
extern "C" fn objc_allocateClassPair(superclass: u64, name: u64, extra_bytes: usize) -> u64 with { Ffi }
extern "C" fn objc_registerClassPair(cls: u64) with { Ffi }
extern "C" fn class_addMethod(cls: u64, sel: u64, imp: FnPtr, types: u64) -> u8 with { Ffi }
extern "C" fn strlen(s: u64) -> usize with { Ffi }

// Live Flint C callback registered as an Objective-C method: `- (long long)computeSum:(long long)a with:(long long)b`
extern "C" fn flint_objc_compute_sum(self_obj: u64, sel: u64, a: i64, b: i64) -> i64 {
    if self_obj == 0 || sel == 0 {
        return -1
    }
    a * 10 + b
}

// Live Flint C callback registered as an HFA struct-by-value Objective-C method: `- (CGRect)shiftRect:(CGRect)r`
extern "C" fn flint_objc_shift_rect(self_obj: u64, sel: u64, r: CGRect) -> CGRect {
    if self_obj == 0 || sel == 0 {
        return r
    }
    CGRect {
        origin: CGPoint { x: r.origin.x + 100.0, y: r.origin.y - 25.0 },
        size: CGSize { w: r.size.w * 2.0, h: r.size.h + 10.0 },
    }
}

test "live Objective-C NSString + dynamic class_addMethod scalar & CGRect callbacks via objc_msgSend" {
    provide { Ffi } {
        // 1. Live NSString creation & inspection via `objc_getClass`, `sel_registerName`, and `objc_msgSend` CallIndirect!
        let ns_string_cls = objc_getClass(Ffi.slice_ptr("NSString"))
        check ns_string_cls != 0

        let sel_from_utf8 = sel_registerName(Ffi.slice_ptr("stringWithUTF8String:"))
        let sel_length = sel_registerName(Ffi.slice_ptr("length"))
        let sel_utf8 = sel_registerName(Ffi.slice_ptr("UTF8String"))
        check sel_from_utf8 != 0
        check sel_length != 0
        check sel_utf8 != 0

        let msg_send_raw = Ffi.fn_ptr(objc_msgSend)
        check msg_send_raw != 0

        // Call `+[NSString stringWithUTF8String:"Hello Flint Cocoa!"]` via Ffi.call3 (`CallIndirect`)
        let ns_str = Ffi.call3(msg_send_raw, ns_string_cls, sel_from_utf8, Ffi.slice_ptr("Hello Flint Cocoa!"))
        check ns_str != 0

        // Call `-[NSString length]` via typed function pointer (`CallIndirectC`)
        let send_u64_0 = msg_send_raw as extern "C" fn(u64, u64) -> u64
        let len = send_u64_0(ns_str, sel_length)
        check len == 18

        // Call `-[NSString UTF8String]` and verify C string length + first byte 'H' (72)
        let cstr_ptr = send_u64_0(ns_str, sel_utf8)
        check cstr_ptr != 0
        check strlen(cstr_ptr) == 18
        check Ffi.read_u8(cstr_ptr) == 72

        // 2. Dynamically allocate a brand-new Objective-C class and attach live Flint callbacks!
        let ns_obj_cls = objc_getClass(Ffi.slice_ptr("NSObject"))
        check ns_obj_cls != 0
        let custom_cls = objc_allocateClassPair(ns_obj_cls, Ffi.slice_ptr("FlintDynamicObjCBridge"), 0)
        check custom_cls != 0

        let sel_sum = sel_registerName(Ffi.slice_ptr("computeSum:with:"))
        let ok1 = class_addMethod(custom_cls, sel_sum, flint_objc_compute_sum, Ffi.slice_ptr("q@:qq"))
        check ok1 == 1

        let sel_shift = sel_registerName(Ffi.slice_ptr("shiftRect:"))
        let ok2 = class_addMethod(
            custom_cls,
            sel_shift,
            flint_objc_shift_rect,
            Ffi.slice_ptr("{CGRect={CGPoint=dd}{CGSize=dd}}@:{CGRect={CGPoint=dd}{CGSize=dd}}"),
        )
        check ok2 == 1

        objc_registerClassPair(custom_cls)

        // Instantiate `[[FlintDynamicObjCBridge alloc] init]` via `objc_msgSend`
        let sel_alloc = sel_registerName(Ffi.slice_ptr("alloc"))
        let sel_init = sel_registerName(Ffi.slice_ptr("init"))
        let raw_inst = send_u64_0(custom_cls, sel_alloc)
        check raw_inst != 0
        let inst = send_u64_0(raw_inst, sel_init)
        check inst != 0

        // Round-trip 1: scalar callback `[inst computeSum:19 with:23]` -> 19 * 10 + 23 = 213!
        let send_sum = msg_send_raw as extern "C" fn(u64, u64, i64, i64) -> i64
        let sum_res = send_sum(inst, sel_sum, 19, 23)
        check sum_res == 213

        // Round-trip 2: HFA 4x f64 CGRect struct-by-value callback `[inst shiftRect:r]` through `objc_msgSend`!
        let send_rect = msg_send_raw as extern "C" fn(u64, u64, CGRect) -> CGRect
        let in_r = CGRect {
            origin: CGPoint { x: 12.5, y: 50.0 },
            size: CGSize { w: 30.0, h: 40.0 },
        }
        let out_r = send_rect(inst, sel_shift, in_r)
        check out_r.origin.x == 112.5
        check out_r.origin.y == 25.0
        check out_r.size.w == 60.0
        check out_r.size.h == 50.0
    }
}
"#;

    let bin = run_arm64_test_prog("objc_runtime", src);
    let fw_path = b"/System/Library/Frameworks/Foundation.framework/Foundation";
    let objc_path = b"/usr/lib/libobjc.A.dylib";
    assert!(
        bin.windows(fw_path.len()).any(|w| w == fw_path),
        "missing Foundation LC_LOAD_DYLIB"
    );
    assert!(
        bin.windows(objc_path.len()).any(|w| w == objc_path),
        "missing libobjc LC_LOAD_DYLIB"
    );
}

#[test]
fn desktop_ffi_4_struct_by_value_abi_matrix_and_linux_dt_needed() {
    // Exercises ALL C-ABI struct classes on both AAPCS64 and SysV AMD64:
    // - HFA 4x f32 (`Vec4f`: s0..s3 on ARM64, [SSE, SSE] xmm0..xmm1 on SysV)
    // - Small <= 16B integer struct (`PairI32`: x0 on ARM64, [INT] rax on SysV)
    // - Small <= 16B mixed struct (`Mix16`: x0..x1 on ARM64, [INT, SSE] rdi/xmm0 & rax/xmm0 on SysV)
    // - Large > 16B non-HFA struct (`Big24`: ptr-in-x0 / x8-sret on ARM64, stack / rdi-sret on SysV)
    // - Large 32B HFA (`CGRect`: d0..d3 on ARM64, MEMORY stack / rdi-sret on SysV)
    // Also verifies `@link(framework = ...)` + `@link(lib = ...)` cross-platform gating & ELF `DT_NEEDED`!
    let src = r#"
@cfg(macos)
@link(framework = "CoreGraphics")

@cfg(linux)
@link(lib = "m")
@link(lib = "z")

struct Vec4f {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

struct PairI32 {
    a: i32,
    b: i32,
}

struct Mix16 {
    tag: i64,
    val: f64,
}

struct Big24 {
    a: i64,
    b: i64,
    c: i64,
}

struct CGPoint {
    x: f64,
    y: f64,
}

struct CGSize {
    w: f64,
    h: f64,
}

struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

extern "C" fn add_vec4f(u: Vec4f, v: Vec4f) -> Vec4f {
    Vec4f {
        x: u.x + v.x,
        y: u.y + v.y,
        z: u.z + v.z,
        w: u.w + v.w,
    }
}

extern "C" fn swap_pair_i32(p: PairI32) -> PairI32 {
    PairI32 { a: p.b + 1, b: p.a - 1 }
}

extern "C" fn transform_mix16(m: Mix16, k: i64) -> Mix16 {
    Mix16 { tag: m.tag + k, val: m.val * 2.5 }
}

extern "C" fn sum_and_bump_big24(b: Big24, d: i64) -> Big24 {
    Big24 { a: b.a + d, b: b.b + b.a, c: b.c + b.b + d }
}

extern "C" fn scale_rect(r: CGRect, s: f64) -> CGRect {
    CGRect {
        origin: CGPoint { x: r.origin.x * s, y: r.origin.y * s },
        size: CGSize { w: r.size.w * s, h: r.size.h * s },
    }
}

test "full C-ABI struct-by-value matrix (direct + indirect)" {
    provide { Ffi } {
        // 1. 4x f32 HFA (s0..s3 on ARM64, xmm0..xmm1 on SysV)
        let v1 = Vec4f { x: 1.5f32, y: 2.0f32, z: -3.5f32, w: 4.0f32 }
        let v2 = Vec4f { x: 0.5f32, y: 3.0f32, z: 1.5f32, w: -1.0f32 }
        let vr = add_vec4f(v1, v2)
        check vr.x == 2.0f32
        check vr.y == 5.0f32
        check vr.z == -2.0f32
        check vr.w == 3.0f32

        let add_v_fp = add_vec4f as extern "C" fn(Vec4f, Vec4f) -> Vec4f
        let vr2 = add_v_fp(vr, v2)
        check vr2.x == 2.5f32
        check vr2.y == 8.0f32
        check vr2.z == -0.5f32
        check vr2.w == 2.0f32

        // 2. Small 8-byte packed i32 struct
        let p = swap_pair_i32(PairI32 { a: -10 as i32, b: 25 as i32 })
        check p.a == 26
        check p.b == -11

        // 3. Mixed 16-byte struct (int + f64)
        let m_fp = transform_mix16 as extern "C" fn(Mix16, i64) -> Mix16
        let m = m_fp(Mix16 { tag: 7, val: 4.0 }, 35)
        check m.tag == 42
        check m.val == 10.0

        // 4. Large 24-byte non-HFA struct (x8 sret on ARM64, hidden rdi sret + stack arg on SysV)
        let b_in = Big24 { a: 10, b: 20, c: 30 }
        let b_out = sum_and_bump_big24(b_in, 5)
        check b_out.a == 15
        check b_out.b == 30
        check b_out.c == 55
        // Ensure original caller struct was NOT mutated!
        check b_in.a == 10
        check b_in.b == 20
        check b_in.c == 30

        let b_fp = sum_and_bump_big24 as extern "C" fn(Big24, i64) -> Big24
        let b_out2 = b_fp(b_out, -5)
        check b_out2.a == 10
        check b_out2.b == 45
        check b_out2.c == 80

        // 5. 32-byte CGRect (HFA on ARM64, MEMORY on SysV)
        let rect_fp = scale_rect as extern "C" fn(CGRect, f64) -> CGRect
        let r = rect_fp(
            CGRect {
                origin: CGPoint { x: 2.0, y: 3.0 },
                size: CGSize { w: 4.0, h: 5.0 },
            },
            3.0,
        )
        check r.origin.x == 6.0
        check r.origin.y == 9.0
        check r.size.w == 12.0
        check r.size.h == 15.0
    }
}
"#;

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    run_arm64_test_prog("struct_matrix", src);

    let x64_elf = build_and_verify_x86_64_elf("struct_matrix", src);
    // Verify Linux ELF64 emitted DT_NEEDED entries for libm.so.6 and libz.so.1 and ignored CoreGraphics!
    assert!(
        x64_elf.windows(9).any(|w| w == b"libm.so.6"),
        "missing libm.so.6 DT_NEEDED in Linux ELF64"
    );
    assert!(
        x64_elf.windows(9).any(|w| w == b"libz.so.1"),
        "missing libz.so.1 DT_NEEDED in Linux ELF64"
    );
    assert!(
        !x64_elf.windows(12).any(|w| w == b"CoreGraphics"),
        "macOS CoreGraphics framework should not appear in Linux ELF64"
    );
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn desktop_ffi_5_multi_framework_dedup_and_clang_abi_interop() {
    // 1. Verify multi-framework linking & deduplication (`Cocoa`, `Foundation`, `CoreGraphics`,
    //    `WebKit`, `Security`, `Carbon`) executes cleanly on macOS ARM64 dyld!
    let fw_src = r#"
@link(framework = "Cocoa")
@link(framework = "Foundation")
@link(framework = "CoreGraphics")
@link(framework = "WebKit")
@link(framework = "Security")
@link(framework = "Carbon")
@link(framework = "Foundation")
@link(lib = "z")

extern "C" fn objc_getClass(name: u64) -> u64 with { Ffi }
extern "C" fn zlibVersion() -> u64 with { Ffi }

test "multi-framework linking (Cocoa, WebKit, Security, Carbon, CoreGraphics, Foundation, libz)" {
    provide { Ffi } {
        // Auto-linked libobjc resolves NSApplication (from AppKit/Cocoa) and WKWebView (from WebKit)!
        let app_cls = objc_getClass(Ffi.slice_ptr("NSApplication"))
        let wk_cls = objc_getClass(Ffi.slice_ptr("WKWebView"))
        check app_cls != 0
        check wk_cls != 0
        // Linked libz resolves zlibVersion() returning non-null C version string!
        let zv = zlibVersion()
        check zv != 0
        check Ffi.read_u8(zv) >= 48
    }
}
"#;
    let bin = run_arm64_test_prog("multi_fw", fw_src);
    for fw in ["Cocoa", "Foundation", "CoreGraphics", "WebKit", "Security", "Carbon"] {
        let p = format!("/System/Library/Frameworks/{fw}.framework/{fw}");
        let count = bin.windows(p.len()).filter(|w| *w == p.as_bytes()).count();
        assert_eq!(count, 1, "expected exactly 1 LC_LOAD_DYLIB for {p}, found {count}");
    }
    let zlib_p = b"/usr/lib/libz.1.dylib";
    assert!(
        bin.windows(zlib_p.len()).any(|w| w == zlib_p),
        "missing libz.1.dylib LC_LOAD_DYLIB"
    );

    // 2. Verify exact AAPCS64 ABI compatibility against real Apple `clang` C code for ALL struct classes
    //    (4x f32 HFA in s0..s3, <=16B int/mixed in x0..x1, >16B non-HFA via x8 sret, AND C->Flint callback!).
    let c_path = std::env::temp_dir().join(format!("flint_arm64_abi_probe_{}.c", std::process::id()));
    let dylib_path = std::env::temp_dir().join(format!("libflint_arm64_abi_probe_{}.dylib", std::process::id()));
    let c_src = r#"
#include <stdint.h>
typedef struct { float x, y, z, w; } Vec4f;
typedef struct { int32_t a, b; } PairI32;
typedef struct { int64_t tag; double val; } Mix16;
typedef struct { int64_t a, b, c; } Big24;

Vec4f clang_add_vec4f(Vec4f u, Vec4f v) {
    return (Vec4f){ u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w };
}
PairI32 clang_swap_pair_i32(PairI32 p) {
    return (PairI32){ p.b + 1, p.a - 1 };
}
Mix16 clang_transform_mix16(Mix16 m, int64_t k) {
    return (Mix16){ m.tag + k, m.val * 2.5 };
}
Big24 clang_bump_big24(Big24 b, int64_t d) {
    b.a += d;
    return (Big24){ b.a, b.b + b.a, b.c + b.b + d };
}
Big24 clang_call_big24_cb(Big24 (*cb)(Big24, int64_t), Big24 b, int64_t d) {
    return cb(b, d);
}
"#;
    std::fs::write(&c_path, c_src).expect("write probe c");
    let cc = Command::new("clang")
        .args([
            "-O2",
            "-shared",
            c_path.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
        ])
        .output()
        .expect("run clang");
    let _ = std::fs::remove_file(&c_path);
    assert!(cc.status.success(), "clang failed: {}", String::from_utf8_lossy(&cc.stderr));

    let fl_src = format!(
        r#"
@link(lib = "{}")

struct Vec4f {{ x: f32, y: f32, z: f32, w: f32 }}
struct PairI32 {{ a: i32, b: i32 }}
struct Mix16 {{ tag: i64, val: f64 }}
struct Big24 {{ a: i64, b: i64, c: i64 }}

extern "C" fn clang_add_vec4f(u: Vec4f, v: Vec4f) -> Vec4f with {{ Ffi }}
extern "C" fn clang_swap_pair_i32(p: PairI32) -> PairI32 with {{ Ffi }}
extern "C" fn clang_transform_mix16(m: Mix16, k: i64) -> Mix16 with {{ Ffi }}
extern "C" fn clang_bump_big24(b: Big24, d: i64) -> Big24 with {{ Ffi }}
extern "C" fn clang_call_big24_cb(cb: extern "C" fn(Big24, i64) -> Big24, b: Big24, d: i64) -> Big24 with {{ Ffi }}

extern "C" fn flint_big24_cb(b: Big24, d: i64) -> Big24 {{
    Big24 {{ a: b.a * 2, b: b.b + d, c: b.c - d }}
}}

test "live AAPCS64 struct-by-value interop against Apple clang dylib" {{
    provide {{ Ffi }} {{
        let v = clang_add_vec4f(
            Vec4f {{ x: 1.5f32, y: 2.0f32, z: -3.5f32, w: 4.0f32 }},
            Vec4f {{ x: 0.5f32, y: 3.0f32, z: 1.5f32, w: -1.0f32 }},
        )
        check v.x == 2.0f32
        check v.y == 5.0f32
        check v.z == -2.0f32
        check v.w == 3.0f32

        let p = clang_swap_pair_i32(PairI32 {{ a: -10 as i32, b: 25 as i32 }})
        check p.a == 26
        check p.b == -11

        let m = clang_transform_mix16(Mix16 {{ tag: 7, val: 4.0 }}, 35)
        check m.tag == 42
        check m.val == 10.0

        let orig = Big24 {{ a: 10, b: 20, c: 30 }}
        let b = clang_bump_big24(orig, 5)
        check b.a == 15
        check b.b == 35
        check b.c == 55
        // C callee mutated its by-value param copy (`b.a += d`); caller's `orig` MUST remain intact!
        check orig.a == 10

        let r = clang_call_big24_cb(flint_big24_cb, orig, 7)
        check r.a == 20
        check r.b == 27
        check r.c == 23
    }}
}}
"#,
        dylib_path.to_str().unwrap()
    );
    let _ = run_arm64_test_prog("clang_abi", &fl_src);
    let _ = std::fs::remove_file(&dylib_path);
}
