use super::*;
use flint_ir::{InlineHint, SlotId, SsaBlock};
use std::process::Command;

#[test]
fn objdump_verifies_regalloc_cmov_sse2_avx2_and_avx512() {
    // Build a real multi-block SSA program exercising:
    // - Loop-weighted GPR + FP/SIMD register allocation & compare-and-branch fusion
    // - Branchless `cmov` for `Select`
    // - Scalar `f32`/`f64` SSE2 (`addss`, `addsd`, `sqrtsd`, `ucomisd`, `FCast`, `FUnary`)
    // - SSE2 `f32x4` + `u8x16`
    // - AVX2 + FMA3: `f32x8` (splat/load/add/fma/hsum/store), `f64x4` (splat/load/fma/hsum), `u8x32` (count_eq)
    // - AVX-512: `f32x16` (splat/load/fma/hsum/store), `f64x8` (splat/load/fma/hsum), `u8x64` (count_eq)
    let mut next_v = 0u32;
    let mut nv = || {
        let id = ValId(next_v);
        next_v += 1;
        id
    };

    // Allocate all ValIds
    let p_buf = nv();
    let p_n = nv();
    let p_f1 = nv();
    let p_f2 = nv();

    let v_zero = nv();
    let v_one = nv();
    let v_ten = nv();
    let v_cond_sel = nv();
    let v_sel = nv();

    // Scalar SSE2 f32/f64
    let v_f32_a = nv();
    let v_f32_b = nv();
    let v_f32_sum = nv();
    let v_f64_a = nv();
    let v_f64_b = nv();
    let v_f64_sum = nv();
    let v_f64_sqrt = nv();
    let v_f64_neg = nv();
    let v_f64_abs = nv();
    let v_fcmp = nv();
    let v_u64_to_f64 = nv();
    let v_f64_to_u64 = nv();

    // SSE2 f32x4 + u8x16
    let v_f32x4_s = nv();
    let v_f32x4_l = nv();
    let v_f32x4_f = nv();
    let v_f32x4_h = nv();
    let v_u8_needle = nv();
    let v_u8x16_s = nv();
    let v_u8x16_l = nv();
    let v_u8x16_eq = nv();
    let v_u8x16_cnt = nv();

    // AVX2 f32x8 / f64x4 / u8x32
    let v_f32x8_s = nv();
    let v_f32x8_l = nv();
    let v_f32x8_fma = nv();
    let v_f32x8_h = nv();
    let v_f64x4_s = nv();
    let v_f64x4_l = nv();
    let v_f64x4_fma = nv();
    let v_f64x4_h = nv();
    let v_u8x32_s = nv();
    let v_u8x32_l = nv();
    let v_u8x32_cnt = nv();

    // AVX-512 f32x16 / f64x8 / u8x64
    let v_f32x16_s = nv();
    let v_f32x16_l = nv();
    let v_f32x16_fma = nv();
    let v_f32x16_h = nv();
    let v_f64x8_s = nv();
    let v_f64x8_l = nv();
    let v_f64x8_fma = nv();
    let v_f64x8_h = nv();
    let v_u8x64_s = nv();
    let v_u8x64_l = nv();
    let v_u8x64_cnt = nv();

    // Loop variables
    let v_i_load = nv();
    let v_loop_cmp = nv();
    let v_acc_load = nv();
    let v_acc_add1 = nv();
    let v_acc_add2 = nv();
    let v_acc_add3 = nv();
    let v_i_next = nv();
    let v_final_acc = nv();
    let v_ret_sum1 = nv();
    let v_ret_sum2 = nv();
    let v_ret_sum3 = nv();
    let v_hsum_sum = nv();
    let v_hsum_i64 = nv();
    let v_ret = nv();

    // Slots: 0 = i (I64), 1 = acc (I64), 2 = f64_acc (F64), 3 = avx2_acc (V256), 4 = avx512_acc (V512)
    let slots = vec![SsaTy::I64, SsaTy::I64, SsaTy::F64, SsaTy::V256, SsaTy::V512];

    let bb0 = SsaBlock {
        id: BlockId(0),
        params: vec![
            (p_buf, SsaTy::Ptr),
            (p_n, SsaTy::I64),
            (p_f1, SsaTy::F32),
            (p_f2, SsaTy::F64),
        ],
        insts: vec![
            SsaInst::ConstI64 { dst: v_zero, val: 0 },
            SsaInst::ConstI64 { dst: v_one, val: 1 },
            SsaInst::ConstI64 { dst: v_ten, val: 10 },
            SsaInst::BinOp {
                dst: v_cond_sel,
                op: SsaBinOp::Gt,
                lhs: p_n,
                rhs: v_ten,
            },
            SsaInst::Select {
                dst: v_sel,
                cond: v_cond_sel,
                if_true: p_n,
                if_false: v_ten,
            },
            SsaInst::SlotStore { slot: SlotId(0), val: v_zero },
            SsaInst::SlotStore { slot: SlotId(1), val: v_sel },
            // Scalar SSE2 f32 / f64
            SsaInst::ConstF32 { dst: v_f32_a, bits: 1.5f32.to_bits() },
            SsaInst::FBinOp {
                dst: v_f32_sum,
                op: SsaFBinOp::Add,
                ty: SsaTy::F32,
                lhs: p_f1,
                rhs: v_f32_a,
            },
            SsaInst::ConstF32 { dst: v_f32_b, bits: 2.25f32.to_bits() },
            SsaInst::ConstF64 { dst: v_f64_a, bits: 4.0f64.to_bits() },
            SsaInst::FBinOp {
                dst: v_f64_sum,
                op: SsaFBinOp::Add,
                ty: SsaTy::F64,
                lhs: p_f2,
                rhs: v_f64_a,
            },
            SsaInst::FUnary {
                dst: v_f64_sqrt,
                op: SsaFUnaryOp::Sqrt,
                ty: SsaTy::F64,
                val: v_f64_sum,
            },
            SsaInst::FUnary {
                dst: v_f64_neg,
                op: SsaFUnaryOp::Neg,
                ty: SsaTy::F64,
                val: v_f64_sqrt,
            },
            SsaInst::FUnary {
                dst: v_f64_abs,
                op: SsaFUnaryOp::Abs,
                ty: SsaTy::F64,
                val: v_f64_neg,
            },
            SsaInst::ConstF64 { dst: v_f64_b, bits: 1.25f64.to_bits() },
            SsaInst::FCmp {
                dst: v_fcmp,
                op: SsaFCmpOp::Ge,
                ty: SsaTy::F64,
                lhs: v_f64_abs,
                rhs: v_f64_b,
            },
            SsaInst::FCast {
                dst: v_u64_to_f64,
                kind: SsaFCastKind::U64ToF64,
                val: v_sel,
            },
            SsaInst::FCast {
                dst: v_f64_to_u64,
                kind: SsaFCastKind::F64ToU64,
                val: v_u64_to_f64,
            },
            SsaInst::SlotStore { slot: SlotId(2), val: v_f64_abs },
            // Init vector accumulators
            SsaInst::VecSplat {
                dst: v_f32x8_s,
                kind: VecKind::F32x8,
                val: v_f32_sum,
            },
            SsaInst::SlotStore { slot: SlotId(3), val: v_f32x8_s },
            SsaInst::VecSplat {
                dst: v_f32x16_s,
                kind: VecKind::F32x16,
                val: v_f32_b,
            },
            SsaInst::SlotStore { slot: SlotId(4), val: v_f32x16_s },
        ],
        term: Terminator::Jump {
            target: BlockId(1),
            args: vec![],
        },
        is_loop_header: false,
        inline_exit: None,
    };

    let bb1 = SsaBlock {
        id: BlockId(1),
        params: vec![],
        insts: vec![
            SsaInst::SlotLoad { dst: v_i_load, slot: SlotId(0), ty: SsaTy::I64 },
            SsaInst::BinOp {
                dst: v_loop_cmp,
                op: SsaBinOp::Lt,
                lhs: v_i_load,
                rhs: p_n,
            },
        ],
        term: Terminator::Branch {
            cond: v_loop_cmp,
            then_bb: BlockId(2),
            then_args: vec![],
            else_bb: BlockId(3),
            else_args: vec![],
        },
        is_loop_header: true,
        inline_exit: None,
    };

    let bb2 = SsaBlock {
        id: BlockId(2),
        params: vec![],
        insts: vec![
            // SSE2 f32x4 + u8x16
            SsaInst::VecSplat { dst: v_f32x4_s, kind: VecKind::F32x4, val: v_f32_sum },
            SsaInst::VecLoad { dst: v_f32x4_l, kind: VecKind::F32x4, ptr: p_buf, idx: v_i_load },
            SsaInst::VecFma {
                dst: v_f32x4_f,
                kind: VecKind::F32x4,
                acc: v_f32x4_s,
                a: v_f32x4_l,
                b: v_f32x4_s,
            },
            SsaInst::VecHsum { dst: v_f32x4_h, kind: VecKind::F32x4, val: v_f32x4_f },
            SsaInst::ConstI64 { dst: v_u8_needle, val: b'\n' as u64 },
            SsaInst::SimdSplatU8 { dst: v_u8x16_s, byte: v_u8_needle },
            SsaInst::SimdLoad16 { dst: v_u8x16_l, ptr: p_buf, idx: v_i_load },
            SsaInst::SimdEq16 { dst: v_u8x16_eq, a: v_u8x16_l, b: v_u8x16_s },
            SsaInst::SimdCountMask16 { dst: v_u8x16_cnt, mask: v_u8x16_eq },
            // AVX2 f32x8 FMA + hsum + store
            SsaInst::VecLoad { dst: v_f32x8_l, kind: VecKind::F32x8, ptr: p_buf, idx: v_i_load },
            SsaInst::SlotLoad { dst: v_f32x8_fma, slot: SlotId(3), ty: SsaTy::V256 },
            SsaInst::VecFma {
                dst: v_f32x8_h, // reuse temporarily? no, use distinct ValIds!
                kind: VecKind::F32x8,
                acc: v_f32x8_fma,
                a: v_f32x8_l,
                b: v_f32x8_s,
            },
            SsaInst::SlotStore { slot: SlotId(3), val: v_f32x8_h },
            SsaInst::VecStore { kind: VecKind::F32x8, ptr: p_buf, idx: v_i_load, val: v_f32x8_h },
            // AVX2 f64x4 FMA + hsum
            SsaInst::VecSplat { dst: v_f64x4_s, kind: VecKind::F64x4, val: v_f64_abs },
            SsaInst::VecLoad { dst: v_f64x4_l, kind: VecKind::F64x4, ptr: p_buf, idx: v_i_load },
            SsaInst::VecFma {
                dst: v_f64x4_fma,
                kind: VecKind::F64x4,
                acc: v_f64x4_s,
                a: v_f64x4_l,
                b: v_f64x4_s,
            },
            SsaInst::VecHsum { dst: v_f64x4_h, kind: VecKind::F64x4, val: v_f64x4_fma },
            // AVX2 u8x32 count_eq
            SsaInst::VecSplat { dst: v_u8x32_s, kind: VecKind::U8x32, val: v_u8_needle },
            SsaInst::VecLoad { dst: v_u8x32_l, kind: VecKind::U8x32, ptr: p_buf, idx: v_i_load },
            SsaInst::VecCountEq {
                dst: v_u8x32_cnt,
                kind: VecKind::U8x32,
                a: v_u8x32_l,
                b: v_u8x32_s,
            },
            // AVX-512 f32x16 FMA + store
            SsaInst::VecLoad { dst: v_f32x16_l, kind: VecKind::F32x16, ptr: p_buf, idx: v_i_load },
            SsaInst::SlotLoad { dst: v_f32x16_fma, slot: SlotId(4), ty: SsaTy::V512 },
            SsaInst::VecFma {
                dst: v_f32x16_h,
                kind: VecKind::F32x16,
                acc: v_f32x16_fma,
                a: v_f32x16_l,
                b: v_f32x16_s,
            },
            SsaInst::SlotStore { slot: SlotId(4), val: v_f32x16_h },
            SsaInst::VecStore { kind: VecKind::F32x16, ptr: p_buf, idx: v_i_load, val: v_f32x16_h },
            // AVX-512 f64x8 FMA + hsum
            SsaInst::VecSplat { dst: v_f64x8_s, kind: VecKind::F64x8, val: v_f64x4_h },
            SsaInst::VecLoad { dst: v_f64x8_l, kind: VecKind::F64x8, ptr: p_buf, idx: v_i_load },
            SsaInst::VecFma {
                dst: v_f64x8_fma,
                kind: VecKind::F64x8,
                acc: v_f64x8_s,
                a: v_f64x8_l,
                b: v_f64x8_s,
            },
            SsaInst::VecHsum { dst: v_f64x8_h, kind: VecKind::F64x8, val: v_f64x8_fma },
            // AVX-512 u8x64 count_eq
            SsaInst::VecSplat { dst: v_u8x64_s, kind: VecKind::U8x64, val: v_u8_needle },
            SsaInst::VecLoad { dst: v_u8x64_l, kind: VecKind::U8x64, ptr: p_buf, idx: v_i_load },
            SsaInst::VecCountEq {
                dst: v_u8x64_cnt,
                kind: VecKind::U8x64,
                a: v_u8x64_l,
                b: v_u8x64_s,
            },
            // Update loop counters
            SsaInst::SlotStore { slot: SlotId(2), val: v_f64x8_h },
            SsaInst::SlotLoad { dst: v_acc_load, slot: SlotId(1), ty: SsaTy::I64 },
            SsaInst::BinOp {
                dst: v_acc_add1,
                op: SsaBinOp::Add,
                lhs: v_acc_load,
                rhs: v_u8x16_cnt,
            },
            SsaInst::BinOp {
                dst: v_acc_add2,
                op: SsaBinOp::Add,
                lhs: v_acc_add1,
                rhs: v_u8x32_cnt,
            },
            SsaInst::BinOp {
                dst: v_acc_add3,
                op: SsaBinOp::Add,
                lhs: v_acc_add2,
                rhs: v_u8x64_cnt,
            },
            SsaInst::SlotStore { slot: SlotId(1), val: v_acc_add3 },
            SsaInst::MemStoreF32 { ptr: p_buf, idx: v_i_load, val: v_f32x4_h },
            SsaInst::BinOp {
                dst: v_i_next,
                op: SsaBinOp::Add,
                lhs: v_i_load,
                rhs: v_one,
            },
            SsaInst::SlotStore { slot: SlotId(0), val: v_i_next },
        ],
        term: Terminator::Jump {
            target: BlockId(1),
            args: vec![],
        },
        is_loop_header: false,
        inline_exit: None,
    };

    let v_fin_y = nv();
    let v_fin_y_h = nv();
    let v_fin_z = nv();
    let v_fin_z_h = nv();
    let v_fin_f64 = nv();

    let bb3 = SsaBlock {
        id: BlockId(3),
        params: vec![],
        insts: vec![
            SsaInst::SlotLoad { dst: v_fin_y, slot: SlotId(3), ty: SsaTy::V256 },
            SsaInst::VecHsum { dst: v_fin_y_h, kind: VecKind::F32x8, val: v_fin_y },
            SsaInst::SlotLoad { dst: v_fin_z, slot: SlotId(4), ty: SsaTy::V512 },
            SsaInst::VecHsum { dst: v_fin_z_h, kind: VecKind::F32x16, val: v_fin_z },
            SsaInst::FBinOp {
                dst: v_hsum_sum,
                op: SsaFBinOp::Add,
                ty: SsaTy::F32,
                lhs: v_fin_y_h,
                rhs: v_fin_z_h,
            },
            SsaInst::FCast {
                dst: v_hsum_i64,
                kind: SsaFCastKind::F32ToI64,
                val: v_hsum_sum,
            },
            SsaInst::SlotLoad { dst: v_fin_f64, slot: SlotId(2), ty: SsaTy::F64 },
            SsaInst::PrintF64 { val: v_fin_f64 },
            SsaInst::SlotLoad { dst: v_final_acc, slot: SlotId(1), ty: SsaTy::I64 },
            SsaInst::BinOp {
                dst: v_ret_sum1,
                op: SsaBinOp::Add,
                lhs: v_final_acc,
                rhs: v_fcmp,
            },
            SsaInst::BinOp {
                dst: v_ret_sum2,
                op: SsaBinOp::Add,
                lhs: v_ret_sum1,
                rhs: v_f64_to_u64,
            },
            SsaInst::BinOp {
                dst: v_ret_sum3,
                op: SsaBinOp::Add,
                lhs: v_ret_sum2,
                rhs: v_hsum_i64,
            },
            SsaInst::BinOp {
                dst: v_ret,
                op: SsaBinOp::BitXor,
                lhs: v_ret_sum3,
                rhs: v_one,
            },
        ],
        term: Terminator::Return(Some(v_ret)),
        is_loop_header: false,
        inline_exit: None,
    };

    let kernel_fn = SsaFn {
        name: "simd_kernel".to_string(),
        export_name: None,
        params: vec![
            ("buf".to_string(), SsaTy::Ptr),
            ("n".to_string(), SsaTy::I64),
            ("f1".to_string(), SsaTy::F32),
            ("f2".to_string(), SsaTy::F64),
        ],
        ret: SsaTy::I64,
        slots,
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks: vec![bb0, bb1, bb2, bb3],
        next_val: next_v,
    };

    // Main calls `simd_kernel` with an alloca buffer
    let main_fn = SsaFn {
        name: "main".to_string(),
        export_name: Some("main".to_string()),
        params: vec![],
        ret: SsaTy::I64,
        slots: vec![],
        inline_hint: InlineHint::Default,
        c_abi: None,
        blocks: vec![SsaBlock {
            id: BlockId(0),
            params: vec![],
            insts: vec![
                SsaInst::Alloca { dst: ValId(0), bytes: 256 },
                SsaInst::ConstI64 { dst: ValId(1), val: 4 },
                SsaInst::ConstF32 { dst: ValId(2), bits: 2.0f32.to_bits() },
                SsaInst::ConstF64 { dst: ValId(3), bits: 9.0f64.to_bits() },
                SsaInst::Call {
                    dst: Some(ValId(4)),
                    callee: "simd_kernel".to_string(),
                    args: vec![ValId(0), ValId(1), ValId(2), ValId(3)],
                    ret_ty: SsaTy::I64,
                },
            ],
            term: Terminator::Return(Some(ValId(4))),
            is_loop_header: false,
            inline_exit: None,
        }],
        next_val: 5,
    };

    let prog = SsaProgram {
        imports: vec![],
        links: vec![],
        funcs: vec![kernel_fn, main_fn],
        rodata_strs: vec![],
        test_names: vec![],
        http_server: None,
        pass_log: vec![],
        fn_reports: BTreeMap::new(),
    };

    let art = compile_ssa_x86_64(&prog).expect("compile_ssa_x86_64");
    let path = std::env::temp_dir().join("flint_test_x86_64_simd_avx512.elf");
    std::fs::write(&path, &art.binary).expect("write elf");

    let out = Command::new("/usr/bin/objdump")
        .args(["-d", "--arch-name=x86-64"])
        .arg(&path)
        .output()
        .expect("run /usr/bin/objdump");
    let _ = std::fs::remove_file(&path);

    assert!(
        out.status.success(),
        "objdump failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let disasm = String::from_utf8_lossy(&out.stdout);
    if std::env::var_os("FLINT_DUMP_X64").is_some() {
        println!("{disasm}");
    }
    assert!(
        !disasm.is_empty(),
        "objdump produced empty disassembly"
    );
    // Zero invalid / undecodable instruction bytes!
    for line in disasm.lines() {
        assert!(
            !line.contains("<unknown>")
                && !line.contains(".byte")
                && !line.contains("(bad)"),
            "invalid decoded x86-64 instruction in objdump output:\n{line}\nFull disasm:\n{disasm}"
        );
    }

    // Verify presence of all expected x86-64, SSE2, AVX2, and AVX-512 mnemonics/registers
    for expected in [
        "cmov",
        "addss",
        "addsd",
        "sqrtsd",
        "vfmadd231ps",
        "vfmadd231pd",
        "ymm",
        "zmm",
        "vpcmpeqb",
        "vpmovmskb",
        "k1",
        "kmovq",
        "popcnt",
        "vzeroupper",
    ] {
        assert!(
            disasm.contains(expected),
            "expected `{expected}` in objdump output!\nFull disasm:\n{disasm}"
        );
    }
}

#[test]
fn objdump_verifies_evex_high_zmm16_to_zmm31_encodings() {
    // Explicitly test EVEX R'/X/V' high register bits (zmm16..zmm31) + opmask k7
    let mut a = X64Asm::new();
    let entry = a.new_label("_start");
    a.bind(entry);
    a.vmovups_z_z(24, 17);
    a.vaddps_z(28, 19, 25);
    a.vfmadd231ps_z(30, 21, 18);
    a.vfmadd231pd_z(31, 22, 16);
    a.vbroadcastss_z_x(27, 12);
    a.vbroadcastsd_z_x(26, 13);
    a.vpbroadcastb_z_x(25, 14);
    a.vextractf32x8_y_z(11, 28, 1);
    a.vextractf64x4_y_z(12, 31, 1);
    a.vpcmpeqb_k_z_z(7, 29, 20);
    a.kmovq_r64_k(R15, 7);
    a.popcnt_r_r(R14, R15);
    a.vzeroupper();
    a.ret();

    let elf = Elf64Builder::build(a, entry).expect("build elf");
    let path = std::env::temp_dir().join("flint_test_x86_64_zmm31.elf");
    std::fs::write(&path, &elf).expect("write elf");
    let out = Command::new("/usr/bin/objdump")
        .args(["-d", "--arch-name=x86-64"])
        .arg(&path)
        .output()
        .expect("run /usr/bin/objdump");
    let _ = std::fs::remove_file(&path);

    assert!(out.status.success());
    let disasm = String::from_utf8_lossy(&out.stdout);
    for line in disasm.lines() {
        assert!(
            !line.contains("<unknown>") && !line.contains(".byte") && !line.contains("(bad)"),
            "invalid instruction: {line}\n{disasm}"
        );
    }
    for expected in [
        "zmm30",
        "zmm31",
        "zmm21",
        "zmm18",
        "zmm22",
        "zmm16",
        "vfmadd231ps",
        "vfmadd231pd",
        "vextractf32x8",
        "vextractf64x4",
        "vpcmpeqb",
        "k7",
        "kmovq",
        "popcnt",
        "vzeroupper",
    ] {
        assert!(
            disasm.contains(expected),
            "expected `{expected}` in high-ZMM disasm:\n{disasm}"
        );
    }
}

#[test]
fn objdump_verifies_sib_r12_r13_runtime_helpers_and_all_fcast_fcmp() {
    // 1. Direct ModRM/SIB special-case check for RSP/R12 and RBP/R13
    let mut a = X64Asm::new();
    let entry = a.new_label("_start");
    a.bind(entry);
    a.load_mem64(RAX, R12, 0x20);
    a.load_mem64(RBX, R13, 0x20);
    a.store_mem64(R12, 0x40, R13);
    a.load_u64_sib(RAX, R12, R13);
    a.load_u32_sib(RBX, R13, R12);
    a.lea_scaled(R14, R13, R12, 3);
    a.vmovups_y_sib(5, R12, R13, 2);
    a.vmovups_z_sib(22, R13, R12, 3);
    a.vmovdqu8_z_sib(23, R12, R13, 0);
    a.vzeroupper();
    a.ret();

    let elf = Elf64Builder::build(a, entry).expect("build sib elf");
    let path = std::env::temp_dir().join("flint_test_x86_64_sib_r12_r13.elf");
    std::fs::write(&path, &elf).expect("write elf");
    let out = Command::new("/usr/bin/objdump")
        .args(["-d", "--arch-name=x86-64"])
        .arg(&path)
        .output()
        .expect("run /usr/bin/objdump");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success());
    let sib_disasm = String::from_utf8_lossy(&out.stdout);
    for line in sib_disasm.lines() {
        assert!(
            !line.contains("<unknown>") && !line.contains(".byte") && !line.contains("(bad)"),
            "invalid SIB/ModRM instruction: {line}\n{sib_disasm}"
        );
    }
    for expected in ["(%r12,%r13,8)", "(%r13,%r12,4)", "(%r13,%r12,8)", "vmovdqu8"] {
        assert!(
            sib_disasm.contains(expected),
            "expected `{expected}` in SIB disasm:\n{sib_disasm}"
        );
    }

    // 2. Full SSA program exercising runtime helpers + cyclic arg swap + FSelect/FMadd/FCast/FCmp/VecBinOp
    let worker_fn = SsaFn {
        name: "slice_worker".to_string(),
        export_name: None,
        params: vec![
            ("ptr".to_string(), SsaTy::Ptr),
            ("len".to_string(), SsaTy::I64),
            ("needle".to_string(), SsaTy::I64),
        ],
        ret: SsaTy::I64,
        slots: vec![SsaTy::Ptr, SsaTy::I64, SsaTy::I64],
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks: vec![SsaBlock {
            id: BlockId(0),
            params: vec![
                (ValId(0), SsaTy::Ptr),
                (ValId(1), SsaTy::I64),
                (ValId(2), SsaTy::I64),
            ],
            insts: vec![
                SsaInst::SlotStore { slot: SlotId(0), val: ValId(0) },
                SsaInst::SlotStore { slot: SlotId(1), val: ValId(1) },
                SsaInst::SlotStore { slot: SlotId(2), val: ValId(2) },
                SsaInst::SlotLoad { dst: ValId(3), slot: SlotId(1), ty: SsaTy::I64 },
                SsaInst::SlotLoad { dst: ValId(4), slot: SlotId(2), ty: SsaTy::I64 },
                SsaInst::BinOp {
                    dst: ValId(5),
                    op: SsaBinOp::Add,
                    lhs: ValId(3),
                    rhs: ValId(4),
                },
            ],
            term: Terminator::Return(Some(ValId(5))),
            is_loop_header: false,
            inline_exit: None,
        }],
        next_val: 6,
    };

    let swap_fn = SsaFn {
        name: "swap_callee".to_string(),
        export_name: None,
        params: vec![
            ("a".to_string(), SsaTy::I64),
            ("b".to_string(), SsaTy::I64),
            ("fa".to_string(), SsaTy::F64),
            ("fb".to_string(), SsaTy::F64),
        ],
        ret: SsaTy::F64,
        slots: vec![],
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks: vec![SsaBlock {
            id: BlockId(0),
            params: vec![
                (ValId(0), SsaTy::I64),
                (ValId(1), SsaTy::I64),
                (ValId(2), SsaTy::F64),
                (ValId(3), SsaTy::F64),
            ],
            insts: vec![
                SsaInst::FCmp {
                    dst: ValId(4),
                    op: SsaFCmpOp::Eq,
                    ty: SsaTy::F64,
                    lhs: ValId(2),
                    rhs: ValId(3),
                },
                SsaInst::FCmp {
                    dst: ValId(5),
                    op: SsaFCmpOp::Ne,
                    ty: SsaTy::F64,
                    lhs: ValId(2),
                    rhs: ValId(3),
                },
                SsaInst::FSelect {
                    dst: ValId(6),
                    ty: SsaTy::F64,
                    cond: ValId(4),
                    if_true: ValId(2),
                    if_false: ValId(3),
                },
                SsaInst::FMadd {
                    dst: ValId(7),
                    ty: SsaTy::F64,
                    a: ValId(2),
                    b: ValId(3),
                    c: ValId(6),
                },
                SsaInst::FCast { dst: ValId(8), kind: SsaFCastKind::F64ToF32, val: ValId(7) },
                SsaInst::FCast { dst: ValId(9), kind: SsaFCastKind::F32ToBits, val: ValId(8) },
                SsaInst::FCast { dst: ValId(10), kind: SsaFCastKind::BitsToF32, val: ValId(9) },
                SsaInst::FCast { dst: ValId(11), kind: SsaFCastKind::F32ToF64, val: ValId(10) },
                SsaInst::FCast { dst: ValId(12), kind: SsaFCastKind::F64ToBits, val: ValId(11) },
                SsaInst::FCast { dst: ValId(13), kind: SsaFCastKind::BitsToF64, val: ValId(12) },
                SsaInst::PrintU64 { val: ValId(5) },
            ],
            term: Terminator::Return(Some(ValId(13))),
            is_loop_header: false,
            inline_exit: None,
        }],
        next_val: 14,
    };

    let main_fn = SsaFn {
        name: "main".to_string(),
        export_name: Some("main".to_string()),
        params: vec![],
        ret: SsaTy::I64,
        slots: vec![],
        inline_hint: InlineHint::Default,
        c_abi: None,
        blocks: vec![SsaBlock {
            id: BlockId(0),
            params: vec![],
            insts: vec![
                SsaInst::ClockNowNs { dst: ValId(0) },
                SsaInst::ArgvPath { dst: ValId(1) },
                SsaInst::ArgvThreads { dst: ValId(2) },
                SsaInst::Alloca { dst: ValId(3), bytes: 64 },
                SsaInst::MmapFile { out_pair_ptr: ValId(3), path_ptr: ValId(1) },
                SsaInst::ConstI64 { dst: ValId(4), val: 8 },
                SsaInst::AllocZero { dst: ValId(5), count: ValId(4), elem_size: ValId(4) },
                SsaInst::MemSet { dst_ptr: ValId(5), byte_val: ValId(4), bytes: ValId(4) },
                SsaInst::MemCopy { dst_ptr: ValId(3), src_ptr: ValId(5), bytes: ValId(4) },
                SsaInst::RunSliceJobs {
                    callee: "slice_worker".to_string(),
                    jobs_ptr: ValId(5),
                    count: ValId(2),
                },
                SsaInst::Free { ptr: ValId(5) },
                SsaInst::ConstF64 { dst: ValId(6), bits: 3.5f64.to_bits() },
                SsaInst::ConstF64 { dst: ValId(7), bits: 2.0f64.to_bits() },
                SsaInst::Call {
                    dst: Some(ValId(8)),
                    callee: "swap_callee".to_string(),
                    args: vec![ValId(2), ValId(0), ValId(7), ValId(6)],
                    ret_ty: SsaTy::F64,
                },
                SsaInst::PrintF64 { val: ValId(8) },
                SsaInst::PrintU64 { val: ValId(0) },
            ],
            term: Terminator::Return(Some(ValId(2))),
            is_loop_header: false,
            inline_exit: None,
        }],
        next_val: 9,
    };

    let prog = SsaProgram {
        imports: vec![],
        links: vec![],
        funcs: vec![worker_fn, swap_fn, main_fn],
        rodata_strs: vec![],
        test_names: vec![],
        http_server: None,
        pass_log: vec![],
        fn_reports: BTreeMap::new(),
    };

    let art = compile_ssa_x86_64(&prog).expect("compile runtime helpers");
    let path2 = std::env::temp_dir().join("flint_test_x86_64_runtime.elf");
    std::fs::write(&path2, &art.binary).expect("write elf");
    let out2 = Command::new("/usr/bin/objdump")
        .args(["-d", "--arch-name=x86-64"])
        .arg(&path2)
        .output()
        .expect("run /usr/bin/objdump");
    let _ = std::fs::remove_file(&path2);
    assert!(out2.status.success());
    let rt_disasm = String::from_utf8_lossy(&out2.stdout);
    for line in rt_disasm.lines() {
        assert!(
            !line.contains("<unknown>") && !line.contains(".byte") && !line.contains("(bad)"),
            "invalid runtime helper instruction: {line}\n{rt_disasm}"
        );
    }
    assert!(art.imports.contains(&"clock_gettime".to_string()));
    assert!(art.imports.contains(&"printf".to_string()));
    assert!(art.imports.contains(&"pthread_create".to_string()));
    assert!(art.imports.contains(&"mmap".to_string()));
}

#[test]
fn x64_loop_64bit_const_hoisting_and_diag() {
    // Build an FNV-1a + Murmur3 loop with both an inner-defined 64-bit const (`0x100000001b3`)
    // and an outer-defined 64-bit const (`0xff51afd7ed558ccd`). Verify that BOTH are hoisted
    // once into the prologue and ZERO `movabsq` appear inside the loop body!
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    const MURMUR_K: u64 = 0xff51afd7ed558ccd;

    let main_fn = SsaFn {
        name: "main".to_string(),
        export_name: Some("main".to_string()),
        params: vec![],
        ret: SsaTy::I64,
        slots: vec![SsaTy::I64, SsaTy::I64],
        inline_hint: InlineHint::Default,
        c_abi: None,
        blocks: vec![
            SsaBlock {
                id: BlockId(0),
                params: vec![],
                insts: vec![
                    SsaInst::ConstI64 { dst: ValId(0), val: FNV_OFFSET },
                    SsaInst::ConstI64 { dst: ValId(1), val: 0 },
                    SsaInst::ConstI64 { dst: ValId(2), val: MURMUR_K },
                    SsaInst::SlotStore { slot: SlotId(0), val: ValId(0) },
                    SsaInst::SlotStore { slot: SlotId(1), val: ValId(1) },
                ],
                term: Terminator::Jump { target: BlockId(1), args: vec![] },
                is_loop_header: false,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(1),
                params: vec![],
                insts: vec![
                    SsaInst::SlotLoad { dst: ValId(3), slot: SlotId(1), ty: SsaTy::I64 },
                    SsaInst::ConstI64 { dst: ValId(4), val: 16 },
                    SsaInst::BinOp { dst: ValId(5), op: SsaBinOp::Lt, lhs: ValId(3), rhs: ValId(4) },
                ],
                term: Terminator::Branch {
                    cond: ValId(5),
                    then_bb: BlockId(2),
                    then_args: vec![],
                    else_bb: BlockId(3),
                    else_args: vec![],
                },
                is_loop_header: true,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(2),
                params: vec![],
                insts: vec![
                    SsaInst::SlotLoad { dst: ValId(6), slot: SlotId(0), ty: SsaTy::I64 },
                    SsaInst::SlotLoad { dst: ValId(7), slot: SlotId(1), ty: SsaTy::I64 },
                    SsaInst::BinOp { dst: ValId(8), op: SsaBinOp::BitXor, lhs: ValId(6), rhs: ValId(7) },
                    SsaInst::ConstI64 { dst: ValId(9), val: FNV_PRIME },
                    SsaInst::BinOp { dst: ValId(10), op: SsaBinOp::Mul, lhs: ValId(8), rhs: ValId(9) },
                    SsaInst::ConstI64 { dst: ValId(11), val: 33 },
                    SsaInst::BinOp { dst: ValId(12), op: SsaBinOp::Shr, lhs: ValId(6), rhs: ValId(11) },
                    SsaInst::BinOp { dst: ValId(13), op: SsaBinOp::Mul, lhs: ValId(12), rhs: ValId(2) },
                    SsaInst::BinOp { dst: ValId(14), op: SsaBinOp::BitXor, lhs: ValId(10), rhs: ValId(13) },
                    SsaInst::SlotStore { slot: SlotId(0), val: ValId(14) },
                    SsaInst::ConstI64 { dst: ValId(15), val: 1 },
                    SsaInst::BinOp { dst: ValId(16), op: SsaBinOp::Add, lhs: ValId(7), rhs: ValId(15) },
                    SsaInst::SlotStore { slot: SlotId(1), val: ValId(16) },
                ],
                term: Terminator::Jump { target: BlockId(1), args: vec![] },
                is_loop_header: false,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(3),
                params: vec![],
                insts: vec![SsaInst::SlotLoad { dst: ValId(17), slot: SlotId(0), ty: SsaTy::I64 }],
                term: Terminator::Return(Some(ValId(17))),
                is_loop_header: false,
                inline_exit: None,
            },
        ],
        next_val: 18,
    };

    let mut fn_reports = BTreeMap::new();
    let mut slot_names = BTreeMap::new();
    slot_names.insert(0, "h".to_string());
    slot_names.insert(1, "i".to_string());
    fn_reports.insert(
        "main".to_string(),
        FnOptReport {
            slot_names,
            ..Default::default()
        },
    );

    let prog = SsaProgram {
        imports: vec![],
        links: vec![],
        funcs: vec![main_fn],
        rodata_strs: vec![],
        test_names: vec![],
        http_server: None,
        pass_log: vec![],
        fn_reports,
    };

    let art = compile_ssa_x86_64(&prog).expect("compile x64 loop const hoist");
    let rep = &art.fn_codegen["main"];
    assert_eq!(rep.loops.len(), 1, "expected 1 natural loop");
    let lp = &rep.loops[0];
    assert_eq!(lp.const_remat_count, 0, "both 64-bit constants should be hoisted out of loop");
    assert!(lp.insts > 0 && lp.bytes > 0);
    assert_eq!(lp.live_across, vec!["h".to_string(), "i".to_string()]);
    assert!(lp.peak_gpr_pressure >= 4);

    // Verify each 64-bit immediate byte pattern appears EXACTLY ONCE in the ELF (in prologue only!)
    let fnv_pat = FNV_PRIME.to_le_bytes();
    let mur_pat = MURMUR_K.to_le_bytes();
    let fnv_occ = art.binary.windows(8).filter(|w| *w == fnv_pat).count();
    let mur_occ = art.binary.windows(8).filter(|w| *w == mur_pat).count();
    assert_eq!(fnv_occ, 1, "FNV_PRIME should appear exactly once (hoisted in prologue)");
    assert_eq!(mur_occ, 1, "MURMUR_K should appear exactly once (hoisted in prologue)");

    // Disassemble with /usr/bin/objdump to double-check valid x86-64 and zero movabsq after loop header
    let path = std::env::temp_dir().join("flint_test_x64_loop_const_hoist.elf");
    std::fs::write(&path, &art.binary).expect("write elf");
    let out = Command::new("/usr/bin/objdump")
        .args(["-d", "--arch-name=x86-64"])
        .arg(&path)
        .output()
        .expect("run /usr/bin/objdump");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success());
    let disasm = String::from_utf8_lossy(&out.stdout);
    let main_sec = disasm.split("<main>:").nth(1).expect("main section");
    let main_only = main_sec.split("\n\n").next().unwrap_or(main_sec);
    // All 3 movabsq (FNV_OFFSET + FNV_PRIME + MURMUR_K) must appear BEFORE the first `cmpq` (loop header)!
    let cmp_pos = main_only.find("cmpq").expect("loop cmpq");
    let after_cmp = &main_only[cmp_pos..];
    assert!(
        !after_cmp.contains("movabsq"),
        "unexpected movabsq inside loop body:\n{main_only}"
    );
}

#[test]
fn parallel_moves_reject_duplicate_destinations() {
    let mut a = X64Asm::new();
    // Valid cycle and distinct destinations succeed
    assert!(emit_parallel_gpr_moves(&mut a, &[(RDI, RSI), (RSI, RDI), (RDX, RCX)]).is_ok());
    assert!(emit_parallel_vec_moves(
        &mut a,
        &[(0, 1, SsaTy::F64), (1, 0, SsaTy::F64), (2, 3, SsaTy::F32)],
    )
    .is_ok());

    // Duplicate GPR destination (both non-self and colliding with self-move) must fail loudly
    let err1 = emit_parallel_gpr_moves(&mut a, &[(RDI, RSI), (RDI, RDX)]).unwrap_err();
    assert!(err1.contains("duplicate x86-64 GPR destination"), "got: {err1}");
    let err2 = emit_parallel_gpr_moves(&mut a, &[(RDI, RDI), (RDI, RCX)]).unwrap_err();
    assert!(err2.contains("duplicate x86-64 GPR destination"), "got: {err2}");

    // Duplicate vector destination must fail loudly
    let err3 = emit_parallel_vec_moves(&mut a, &[(1, 0, SsaTy::F64), (1, 2, SsaTy::F64)]).unwrap_err();
    assert!(err3.contains("duplicate x86-64 vector destination"), "got: {err3}");
    let err4 = emit_parallel_vec_moves(&mut a, &[(1, 1, SsaTy::F64), (1, 3, SsaTy::F64)]).unwrap_err();
    assert!(err4.contains("duplicate x86-64 vector destination"), "got: {err4}");
}

#[test]
fn entry_param_overwritten_before_read_compiles_without_clobber() {
    let f = SsaFn {
        name: "overwrite_in_branch".into(),
        export_name: None,
        params: vec![
            ("x".into(), SsaTy::I64),
            ("y".into(), SsaTy::I64),
            ("c".into(), SsaTy::I64),
        ],
        ret: SsaTy::I64,
        slots: vec![SsaTy::I64, SsaTy::I64, SsaTy::I64],
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks: vec![
            SsaBlock {
                id: BlockId(0),
                params: vec![
                    (ValId(0), SsaTy::I64),
                    (ValId(1), SsaTy::I64),
                    (ValId(2), SsaTy::I64),
                ],
                insts: vec![
                    SsaInst::SlotStore { slot: SlotId(0), val: ValId(0) },
                    SsaInst::SlotStore { slot: SlotId(1), val: ValId(1) },
                    SsaInst::SlotStore { slot: SlotId(2), val: ValId(2) },
                    SsaInst::SlotLoad { dst: ValId(3), slot: SlotId(2), ty: SsaTy::I64 },
                ],
                term: Terminator::Branch {
                    cond: ValId(3),
                    then_bb: BlockId(1),
                    then_args: vec![],
                    else_bb: BlockId(2),
                    else_args: vec![],
                },
                is_loop_header: false,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(1),
                params: vec![],
                insts: vec![
                    SsaInst::ConstI64 { dst: ValId(4), val: 100 },
                    SsaInst::SlotStore { slot: SlotId(0), val: ValId(4) },
                    SsaInst::SlotLoad { dst: ValId(5), slot: SlotId(0), ty: SsaTy::I64 },
                    SsaInst::SlotLoad { dst: ValId(6), slot: SlotId(1), ty: SsaTy::I64 },
                    SsaInst::BinOp { dst: ValId(7), op: SsaBinOp::Add, lhs: ValId(5), rhs: ValId(6) },
                ],
                term: Terminator::Return(Some(ValId(7))),
                is_loop_header: false,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(2),
                params: vec![],
                insts: vec![
                    SsaInst::SlotLoad { dst: ValId(8), slot: SlotId(1), ty: SsaTy::I64 },
                ],
                term: Terminator::Return(Some(ValId(8))),
                is_loop_header: false,
                inline_exit: None,
            },
        ],
        next_val: 9,
    };
    let main_fn = SsaFn {
        name: "main".into(),
        export_name: None,
        params: vec![],
        ret: SsaTy::I64,
        slots: vec![],
        inline_hint: InlineHint::Default,
        c_abi: None,
        blocks: vec![SsaBlock {
            id: BlockId(0),
            params: vec![],
            insts: vec![
                SsaInst::ConstI64 { dst: ValId(0), val: 777 },
                SsaInst::ConstI64 { dst: ValId(1), val: 888 },
                SsaInst::ConstI64 { dst: ValId(2), val: 0 },
                SsaInst::Call {
                    dst: Some(ValId(3)),
                    callee: "overwrite_in_branch".into(),
                    args: vec![ValId(0), ValId(1), ValId(2)],
                    ret_ty: SsaTy::I64,
                },
            ],
            term: Terminator::Return(Some(ValId(3))),
            is_loop_header: false,
            inline_exit: None,
        }],
        next_val: 4,
    };
    let prog = SsaProgram {
        imports: vec![],
        links: vec![],
        funcs: vec![f, main_fn],
        rodata_strs: vec![],
        test_names: vec![],
        http_server: None,
        pass_log: vec![],
        fn_reports: BTreeMap::new(),
    };
    // Compiles cleanly without triggering duplicate-destination parallel move error!
    let art = compile_ssa_x86_64(&prog).expect("compile x64 overwrite_in_branch");
    assert!(art.code_bytes > 0);
}
