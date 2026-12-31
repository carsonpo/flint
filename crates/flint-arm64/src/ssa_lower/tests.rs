use super::*;
use flint_ir::{BlockId, InlineHint, SlotId, SsaBlock};
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

struct FnBuilder {
    name: String,
    params: Vec<(String, SsaTy)>,
    ret: SsaTy,
    slots: Vec<SsaTy>,
    blocks: Vec<SsaBlock>,
    next_val: u32,
    next_chk: u32,
    cur_bb: usize,
}

impl FnBuilder {
    fn new(name: &str, params: Vec<(&str, SsaTy)>, ret: SsaTy) -> (Self, Vec<ValId>) {
        let mut next_val = 0u32;
        let mut entry_params = Vec::new();
        let mut param_vals = Vec::new();
        let mut owned_params = Vec::new();
        for (pname, ty) in params {
            let v = ValId(next_val);
            next_val += 1;
            entry_params.push((v, ty));
            param_vals.push(v);
            owned_params.push((pname.to_string(), ty));
        }
        let entry = SsaBlock {
            id: BlockId(0),
            params: entry_params,
            insts: Vec::new(),
            term: Terminator::Return(None),
            is_loop_header: false,
            inline_exit: None,
        };
        (
            Self {
                name: name.to_string(),
                params: owned_params,
                ret,
                slots: Vec::new(),
                blocks: vec![entry],
                next_val,
                next_chk: 1,
                cur_bb: 0,
            },
            param_vals,
        )
    }

    fn new_val(&mut self) -> ValId {
        let v = ValId(self.next_val);
        self.next_val += 1;
        v
    }

    fn new_slot(&mut self, ty: SsaTy) -> SlotId {
        let s = SlotId(self.slots.len() as u32);
        self.slots.push(ty);
        s
    }

    fn new_block(&mut self, is_loop_header: bool) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(SsaBlock {
            id,
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return(None),
            is_loop_header,
            inline_exit: None,
        });
        id
    }

    fn switch(&mut self, bb: BlockId) {
        self.cur_bb = bb.0 as usize;
    }

    fn emit(&mut self, inst: SsaInst) {
        self.blocks[self.cur_bb].insts.push(inst);
    }

    fn term(&mut self, t: Terminator) {
        self.blocks[self.cur_bb].term = t;
    }

    fn const_i64(&mut self, val: u64) -> ValId {
        let dst = self.new_val();
        self.emit(SsaInst::ConstI64 { dst, val });
        dst
    }

    fn const_f32(&mut self, val: f32) -> ValId {
        let dst = self.new_val();
        self.emit(SsaInst::ConstF32 { dst, bits: val.to_bits() });
        dst
    }

    fn const_f64(&mut self, val: f64) -> ValId {
        let dst = self.new_val();
        self.emit(SsaInst::ConstF64 { dst, bits: val.to_bits() });
        dst
    }

    fn check(&mut self, cond: ValId, id: u32) {
        self.emit(SsaInst::Check { cond, id });
    }

    fn assert_i64_eq(&mut self, got: ValId, expected: u64) {
        let exp = self.const_i64(expected);
        let eq = self.new_val();
        self.emit(SsaInst::BinOp { dst: eq, op: SsaBinOp::Eq, lhs: got, rhs: exp });
        let id = self.next_chk;
        self.next_chk += 1;
        self.check(eq, id);
    }

    fn assert_f32_bits(&mut self, got: ValId, expected: f32) {
        let bits = self.new_val();
        self.emit(SsaInst::FCast { dst: bits, kind: SsaFCastKind::F32ToBits, val: got });
        self.assert_i64_eq(bits, expected.to_bits() as u64);
    }

    fn assert_f64_bits(&mut self, got: ValId, expected: f64) {
        let bits = self.new_val();
        self.emit(SsaInst::FCast { dst: bits, kind: SsaFCastKind::F64ToBits, val: got });
        self.assert_i64_eq(bits, expected.to_bits());
    }

    fn build(self) -> SsaFn {
        SsaFn {
            name: self.name,
            export_name: None,
            params: self.params,
            ret: self.ret,
            slots: self.slots,
            inline_hint: InlineHint::Default,
            c_abi: None,
            blocks: self.blocks,
            next_val: self.next_val,
        }
    }
}

fn make_program(funcs: Vec<SsaFn>) -> SsaProgram {
    SsaProgram {
        imports: Vec::new(),
        links: Vec::new(),
        funcs,
        rodata_strs: Vec::new(),
        test_names: Vec::new(),
        http_server: None,
        pass_log: Vec::new(),
        fn_reports: BTreeMap::new(),
    }
}

fn run_ssa_prog(prog: &SsaProgram, name: &str) -> (String, CompiledArtifact) {
    let art = compile_ssa_arm64_with_asm(prog, name).expect("compile_ssa_arm64_with_asm");
    let path = std::env::temp_dir().join(format!("flint_arm64_test_{name}"));
    std::fs::write(&path, &art.binary).expect("write binary");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&path).output().expect("execute binary");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "binary `{name}` failed with status {:?}\nstdout={}\nstderr={}\nasm:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
        art.asm_listing
    );
    (String::from_utf8(out.stdout).expect("utf8 stdout"), art)
}

#[test]
fn live_scalar_f32_f64_arith_fma_unary_select_cmp_nan_casts_mem_print() {
    let (mut b, _) = FnBuilder::new("main", vec![], SsaTy::Void);

    // 1. f32 arithmetic: add, sub, mul, div, min, max, fma, neg, abs, sqrt
    let a32 = b.const_f32(6.5);
    let b32 = b.const_f32(2.0);
    let add32 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: add32, op: SsaFBinOp::Add, ty: SsaTy::F32, lhs: a32, rhs: b32 });
    b.assert_f32_bits(add32, 8.5f32);

    let a32 = b.const_f32(6.5);
    let b32 = b.const_f32(2.0);
    let sub32 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: sub32, op: SsaFBinOp::Sub, ty: SsaTy::F32, lhs: a32, rhs: b32 });
    b.assert_f32_bits(sub32, 4.5f32);

    let a32 = b.const_f32(6.5);
    let b32 = b.const_f32(2.0);
    let mul32 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: mul32, op: SsaFBinOp::Mul, ty: SsaTy::F32, lhs: a32, rhs: b32 });
    b.assert_f32_bits(mul32, 13.0f32);

    let a32 = b.const_f32(6.5);
    let b32 = b.const_f32(2.0);
    let div32 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: div32, op: SsaFBinOp::Div, ty: SsaTy::F32, lhs: a32, rhs: b32 });
    b.assert_f32_bits(div32, 3.25f32);

    let a32 = b.const_f32(-3.0);
    let b32 = b.const_f32(5.0);
    let min32 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: min32, op: SsaFBinOp::Min, ty: SsaTy::F32, lhs: a32, rhs: b32 });
    b.assert_f32_bits(min32, -3.0f32);

    let a32 = b.const_f32(-3.0);
    let nan32 = b.const_f32(f32::NAN);
    let max32 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: max32, op: SsaFBinOp::Max, ty: SsaTy::F32, lhs: a32, rhs: nan32 });
    b.assert_f32_bits(max32, -3.0f32); // fmaxnm ignores NaN

    let fa = b.const_f32(3.0);
    let fb = b.const_f32(4.0);
    let fc = b.const_f32(5.5);
    let fm32 = b.new_val();
    b.emit(SsaInst::FMadd { dst: fm32, ty: SsaTy::F32, a: fa, b: fb, c: fc });
    b.assert_f32_bits(fm32, 17.5f32);

    let neg_in = b.const_f32(9.0);
    let neg32 = b.new_val();
    b.emit(SsaInst::FUnary { dst: neg32, op: SsaFUnaryOp::Neg, ty: SsaTy::F32, val: neg_in });
    b.assert_f32_bits(neg32, -9.0f32);

    let abs_in = b.const_f32(-9.0);
    let abs32 = b.new_val();
    b.emit(SsaInst::FUnary { dst: abs32, op: SsaFUnaryOp::Abs, ty: SsaTy::F32, val: abs_in });
    let sqrt32 = b.new_val();
    b.emit(SsaInst::FUnary { dst: sqrt32, op: SsaFUnaryOp::Sqrt, ty: SsaTy::F32, val: abs32 });
    b.assert_f32_bits(sqrt32, 3.0f32);

    // 2. f64 arithmetic: add, sub, mul, div, min, max, fma, neg, abs, sqrt
    let a64 = b.const_f64(10.25);
    let b64 = b.const_f64(4.0);
    let add64 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: add64, op: SsaFBinOp::Add, ty: SsaTy::F64, lhs: a64, rhs: b64 });
    b.assert_f64_bits(add64, 14.25f64);

    let a64 = b.const_f64(10.25);
    let b64 = b.const_f64(4.0);
    let sub64 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: sub64, op: SsaFBinOp::Sub, ty: SsaTy::F64, lhs: a64, rhs: b64 });
    b.assert_f64_bits(sub64, 6.25f64);

    let a64 = b.const_f64(10.25);
    let b64 = b.const_f64(4.0);
    let mul64 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: mul64, op: SsaFBinOp::Mul, ty: SsaTy::F64, lhs: a64, rhs: b64 });
    b.assert_f64_bits(mul64, 41.0f64);

    let a64 = b.const_f64(10.25);
    let b64 = b.const_f64(4.0);
    let div64 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: div64, op: SsaFBinOp::Div, ty: SsaTy::F64, lhs: a64, rhs: b64 });
    b.assert_f64_bits(div64, 2.5625f64);

    let a64 = b.const_f64(7.5);
    let nan64 = b.const_f64(f64::NAN);
    let min64 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: min64, op: SsaFBinOp::Min, ty: SsaTy::F64, lhs: nan64, rhs: a64 });
    b.assert_f64_bits(min64, 7.5f64);

    let a64 = b.const_f64(-1.5);
    let b64 = b.const_f64(2.5);
    let max64 = b.new_val();
    b.emit(SsaInst::FBinOp { dst: max64, op: SsaFBinOp::Max, ty: SsaTy::F64, lhs: a64, rhs: b64 });
    b.assert_f64_bits(max64, 2.5f64);

    let da = b.const_f64(1.5);
    let db = b.const_f64(2.5);
    let dc = b.const_f64(-0.75);
    let fm64 = b.new_val();
    b.emit(SsaInst::FMadd { dst: fm64, ty: SsaTy::F64, a: da, b: db, c: dc });
    b.assert_f64_bits(fm64, 3.0f64);

    let neg64_in = b.const_f64(16.0);
    let neg64 = b.new_val();
    b.emit(SsaInst::FUnary { dst: neg64, op: SsaFUnaryOp::Neg, ty: SsaTy::F64, val: neg64_in });
    let abs64 = b.new_val();
    b.emit(SsaInst::FUnary { dst: abs64, op: SsaFUnaryOp::Abs, ty: SsaTy::F64, val: neg64 });
    let sqrt64 = b.new_val();
    b.emit(SsaInst::FUnary { dst: sqrt64, op: SsaFUnaryOp::Sqrt, ty: SsaTy::F64, val: abs64 });
    b.assert_f64_bits(sqrt64, 4.0f64);

    // 3. FSelect for f32 and f64
    let c1 = b.const_i64(1);
    let c0 = b.const_i64(0);
    let t32 = b.const_f32(11.0);
    let f32v = b.const_f32(22.0);
    let s32_t = b.new_val();
    b.emit(SsaInst::FSelect { dst: s32_t, ty: SsaTy::F32, cond: c1, if_true: t32, if_false: f32v });
    b.assert_f32_bits(s32_t, 11.0f32);

    let t32b = b.const_f32(11.0);
    let f32vb = b.const_f32(22.0);
    let s32_f = b.new_val();
    b.emit(SsaInst::FSelect { dst: s32_f, ty: SsaTy::F32, cond: c0, if_true: t32b, if_false: f32vb });
    b.assert_f32_bits(s32_f, 22.0f32);

    let c1b = b.const_i64(7);
    let t64 = b.const_f64(-3.5);
    let f64v = b.const_f64(9.5);
    let s64_t = b.new_val();
    b.emit(SsaInst::FSelect { dst: s64_t, ty: SsaTy::F64, cond: c1b, if_true: t64, if_false: f64v });
    b.assert_f64_bits(s64_t, -3.5f64);

    // 4. FCmp (all 6 ops + NaN semantics!) for f32 and f64
    let fcmp_cases_f64: [(f64, f64, SsaFCmpOp, u64); 18] = [
        (1.0, 2.0, SsaFCmpOp::Eq, 0),
        (1.0, 2.0, SsaFCmpOp::Ne, 1),
        (1.0, 2.0, SsaFCmpOp::Lt, 1),
        (1.0, 2.0, SsaFCmpOp::Le, 1),
        (1.0, 2.0, SsaFCmpOp::Gt, 0),
        (1.0, 2.0, SsaFCmpOp::Ge, 0),
        (2.0, 2.0, SsaFCmpOp::Eq, 1),
        (2.0, 2.0, SsaFCmpOp::Ne, 0),
        (2.0, 2.0, SsaFCmpOp::Lt, 0),
        (2.0, 2.0, SsaFCmpOp::Le, 1),
        (2.0, 2.0, SsaFCmpOp::Gt, 0),
        (2.0, 2.0, SsaFCmpOp::Ge, 1),
        (f64::NAN, 1.0, SsaFCmpOp::Eq, 0),
        (f64::NAN, 1.0, SsaFCmpOp::Ne, 1),
        (f64::NAN, 1.0, SsaFCmpOp::Lt, 0),
        (f64::NAN, 1.0, SsaFCmpOp::Le, 0),
        (f64::NAN, 1.0, SsaFCmpOp::Gt, 0),
        (f64::NAN, 1.0, SsaFCmpOp::Ge, 0),
    ];
    for (x, y, op, expected) in fcmp_cases_f64 {
        let vx = b.const_f64(x);
        let vy = b.const_f64(y);
        let res = b.new_val();
        b.emit(SsaInst::FCmp { dst: res, op, ty: SsaTy::F64, lhs: vx, rhs: vy });
        b.assert_i64_eq(res, expected);

        let vx32 = b.const_f32(x as f32);
        let vy32 = b.const_f32(y as f32);
        let res32 = b.new_val();
        b.emit(SsaInst::FCmp { dst: res32, op, ty: SsaTy::F32, lhs: vx32, rhs: vy32 });
        b.assert_i64_eq(res32, expected);
    }

    // 5. All 14 FCast variants
    let big_u64 = b.const_i64(1u64 << 63);
    let u2f64 = b.new_val();
    b.emit(SsaInst::FCast { dst: u2f64, kind: SsaFCastKind::U64ToF64, val: big_u64 });
    b.assert_f64_bits(u2f64, (1u64 << 63) as f64);

    let big_u64_b = b.const_i64(1u64 << 63);
    let u2f32 = b.new_val();
    b.emit(SsaInst::FCast { dst: u2f32, kind: SsaFCastKind::U64ToF32, val: big_u64_b });
    b.assert_f32_bits(u2f32, (1u64 << 63) as f32);

    let neg_i64 = b.const_i64((-12345i64) as u64);
    let i2f64 = b.new_val();
    b.emit(SsaInst::FCast { dst: i2f64, kind: SsaFCastKind::I64ToF64, val: neg_i64 });
    b.assert_f64_bits(i2f64, -12345.0f64);

    let neg_i64_b = b.const_i64((-321i64) as u64);
    let i2f32 = b.new_val();
    b.emit(SsaInst::FCast { dst: i2f32, kind: SsaFCastKind::I64ToF32, val: neg_i64_b });
    b.assert_f32_bits(i2f32, -321.0f32);

    let f32_u = b.const_f32(42.9);
    let f32_to_u = b.new_val();
    b.emit(SsaInst::FCast { dst: f32_to_u, kind: SsaFCastKind::F32ToU64, val: f32_u });
    b.assert_i64_eq(f32_to_u, 42);

    let f64_u = b.const_f64(123456.78);
    let f64_to_u = b.new_val();
    b.emit(SsaInst::FCast { dst: f64_to_u, kind: SsaFCastKind::F64ToU64, val: f64_u });
    b.assert_i64_eq(f64_to_u, 123456);

    let f32_i = b.const_f32(-42.9);
    let f32_to_i = b.new_val();
    b.emit(SsaInst::FCast { dst: f32_to_i, kind: SsaFCastKind::F32ToI64, val: f32_i });
    b.assert_i64_eq(f32_to_i, (-42i64) as u64);

    let f64_i = b.const_f64(-999.9);
    let f64_to_i = b.new_val();
    b.emit(SsaInst::FCast { dst: f64_to_i, kind: SsaFCastKind::F64ToI64, val: f64_i });
    b.assert_i64_eq(f64_to_i, (-999i64) as u64);

    let f32_w = b.const_f32(1.25);
    let widened = b.new_val();
    b.emit(SsaInst::FCast { dst: widened, kind: SsaFCastKind::F32ToF64, val: f32_w });
    b.assert_f64_bits(widened, 1.25f64);

    let f64_n = b.const_f64(-2.75);
    let narrowed = b.new_val();
    b.emit(SsaInst::FCast { dst: narrowed, kind: SsaFCastKind::F64ToF32, val: f64_n });
    b.assert_f32_bits(narrowed, -2.75f32);

    let raw32 = b.const_i64(0xBF80_0000u64); // -1.0f32 (sign bit set -> test zero-extend!)
    let b2f32 = b.new_val();
    b.emit(SsaInst::FCast { dst: b2f32, kind: SsaFCastKind::BitsToF32, val: raw32 });
    b.assert_f32_bits(b2f32, -1.0f32);

    let raw64 = b.const_i64((-3.5f64).to_bits());
    let b2f64 = b.new_val();
    b.emit(SsaInst::FCast { dst: b2f64, kind: SsaFCastKind::BitsToF64, val: raw64 });
    b.assert_f64_bits(b2f64, -3.5f64);

    // 6. MemLoadF32/MemStoreF32 & MemLoadF64/MemStoreF64 (const & dynamic index)
    let buf = b.new_val();
    b.emit(SsaInst::Alloca { dst: buf, bytes: 64 });
    let idx_slot = b.new_slot(SsaTy::I64);
    let idx1 = b.const_i64(1);
    b.emit(SsaInst::SlotStore { slot: idx_slot, val: idx1 });
    let dyn_idx1 = b.new_val();
    b.emit(SsaInst::SlotLoad { dst: dyn_idx1, slot: idx_slot, ty: SsaTy::I64 });

    let c0 = b.const_i64(0);
    let v32_0 = b.const_f32(1.5);
    b.emit(SsaInst::MemStoreF32 { ptr: buf, idx: c0, val: v32_0 });
    let v32_1 = b.const_f32(-2.25);
    b.emit(SsaInst::MemStoreF32 { ptr: buf, idx: dyn_idx1, val: v32_1 });

    let ld32_0 = b.new_val();
    b.emit(SsaInst::MemLoadF32 { dst: ld32_0, ptr: buf, idx: c0 });
    b.assert_f32_bits(ld32_0, 1.5f32);
    let ld32_1 = b.new_val();
    b.emit(SsaInst::MemLoadF32 { dst: ld32_1, ptr: buf, idx: dyn_idx1 });
    b.assert_f32_bits(ld32_1, -2.25f32);

    let idx2 = b.const_i64(2);
    b.emit(SsaInst::SlotStore { slot: idx_slot, val: idx2 });
    let dyn_idx2 = b.new_val();
    b.emit(SsaInst::SlotLoad { dst: dyn_idx2, slot: idx_slot, ty: SsaTy::I64 });
    let c3 = b.const_i64(3);
    let v64_2 = b.const_f64(123.456);
    b.emit(SsaInst::MemStoreF64 { ptr: buf, idx: dyn_idx2, val: v64_2 });
    let v64_3 = b.const_f64(-987.654);
    b.emit(SsaInst::MemStoreF64 { ptr: buf, idx: c3, val: v64_3 });

    let ld64_2 = b.new_val();
    b.emit(SsaInst::MemLoadF64 { dst: ld64_2, ptr: buf, idx: dyn_idx2 });
    b.assert_f64_bits(ld64_2, 123.456f64);
    let ld64_3 = b.new_val();
    b.emit(SsaInst::MemLoadF64 { dst: ld64_3, ptr: buf, idx: c3 });
    b.assert_f64_bits(ld64_3, -987.654f64);

    // 7. PrintF64 exact output check (verifies Darwin ARM64 varargs ABI `[sp, #0]`!)
    let pi = b.const_f64(std::f64::consts::PI);
    b.emit(SsaInst::PrintF64 { val: pi });
    let neg_v = b.const_f64(-42.5);
    b.emit(SsaInst::PrintF64 { val: neg_v });
    let zero_v = b.const_f64(0.0);
    b.emit(SsaInst::PrintF64 { val: zero_v });

    b.term(Terminator::Return(None));

    let prog = make_program(vec![b.build()]);
    let (stdout, _) = run_ssa_prog(&prog, "scalar_fp_full");
    assert_eq!(stdout, "3.141593\n-42.500000\n0.000000\n");
}

#[test]
fn live_neon_f32x4_ops_and_frameless_dot_product() {
    // Helper leaf function: `dot_f32x4(pa: Ptr, pb: Ptr, n: I64) -> F32`
    let (mut dot, params) = FnBuilder::new(
        "dot_f32x4",
        vec![("pa", SsaTy::Ptr), ("pb", SsaTy::Ptr), ("n", SsaTy::I64)],
        SsaTy::F32,
    );
    let pa_s = dot.new_slot(SsaTy::Ptr);
    let pb_s = dot.new_slot(SsaTy::Ptr);
    let n_s = dot.new_slot(SsaTy::I64);
    let i_s = dot.new_slot(SsaTy::I64);
    let acc_s = dot.new_slot(SsaTy::V128);

    dot.emit(SsaInst::SlotStore { slot: pa_s, val: params[0] });
    dot.emit(SsaInst::SlotStore { slot: pb_s, val: params[1] });
    dot.emit(SsaInst::SlotStore { slot: n_s, val: params[2] });
    let z0 = dot.const_i64(0);
    dot.emit(SsaInst::SlotStore { slot: i_s, val: z0 });
    let fz = dot.const_f32(0.0);
    let vz = dot.new_val();
    dot.emit(SsaInst::VecSplat { dst: vz, kind: VecKind::F32x4, val: fz });
    dot.emit(SsaInst::SlotStore { slot: acc_s, val: vz });

    let hdr = dot.new_block(true);
    let body = dot.new_block(false);
    let exit = dot.new_block(false);
    dot.term(Terminator::Jump { target: hdr, args: vec![] });

    dot.switch(hdr);
    let cur_i = dot.new_val();
    dot.emit(SsaInst::SlotLoad { dst: cur_i, slot: i_s, ty: SsaTy::I64 });
    let cur_n = dot.new_val();
    dot.emit(SsaInst::SlotLoad { dst: cur_n, slot: n_s, ty: SsaTy::I64 });
    let cond = dot.new_val();
    dot.emit(SsaInst::BinOp { dst: cond, op: SsaBinOp::Lt, lhs: cur_i, rhs: cur_n });
    dot.term(Terminator::Branch {
        cond,
        then_bb: body,
        then_args: vec![],
        else_bb: exit,
        else_args: vec![],
    });

    dot.switch(body);
    let bi = dot.new_val();
    dot.emit(SsaInst::SlotLoad { dst: bi, slot: i_s, ty: SsaTy::I64 });
    let bpa = dot.new_val();
    dot.emit(SsaInst::SlotLoad { dst: bpa, slot: pa_s, ty: SsaTy::Ptr });
    let bpb = dot.new_val();
    dot.emit(SsaInst::SlotLoad { dst: bpb, slot: pb_s, ty: SsaTy::Ptr });
    let va = dot.new_val();
    dot.emit(SsaInst::VecLoad { dst: va, kind: VecKind::F32x4, ptr: bpa, idx: bi });
    let vb = dot.new_val();
    dot.emit(SsaInst::VecLoad { dst: vb, kind: VecKind::F32x4, ptr: bpb, idx: bi });
    let old_acc = dot.new_val();
    dot.emit(SsaInst::SlotLoad { dst: old_acc, slot: acc_s, ty: SsaTy::V128 });
    let new_acc = dot.new_val();
    dot.emit(SsaInst::VecFma {
        dst: new_acc,
        kind: VecKind::F32x4,
        acc: old_acc,
        a: va,
        b: vb,
    });
    dot.emit(SsaInst::SlotStore { slot: acc_s, val: new_acc });
    let four = dot.const_i64(4);
    let next_i = dot.new_val();
    dot.emit(SsaInst::BinOp { dst: next_i, op: SsaBinOp::Add, lhs: bi, rhs: four });
    dot.emit(SsaInst::SlotStore { slot: i_s, val: next_i });
    dot.term(Terminator::Jump { target: hdr, args: vec![] });

    dot.switch(exit);
    let final_acc = dot.new_val();
    dot.emit(SsaInst::SlotLoad { dst: final_acc, slot: acc_s, ty: SsaTy::V128 });
    let hsum = dot.new_val();
    dot.emit(SsaInst::VecHsum { dst: hsum, kind: VecKind::F32x4, val: final_acc });
    dot.term(Terminator::Return(Some(hsum)));

    // `main() -> f32`: tests VecSplat, VecLoad, VecStore, VecBinOp (Add/Sub/Mul), VecFma, VecHsum,
    // and calls `dot_f32x4` on 16 floats: a[k] = k+1, b[k] = 2*(k+1) -> dot = 2 * sum(1..=16)^2 = 2992.0!
    let (mut m, _) = FnBuilder::new("main", vec![], SsaTy::F32);
    let pa = m.new_val();
    m.emit(SsaInst::Alloca { dst: pa, bytes: 64 });
    let pb = m.new_val();
    m.emit(SsaInst::Alloca { dst: pb, bytes: 64 });
    let pc = m.new_val();
    m.emit(SsaInst::Alloca { dst: pc, bytes: 64 });

    for k in 0u64..16 {
        let ik = m.const_i64(k);
        let fa = m.const_f32((k + 1) as f32);
        m.emit(SsaInst::MemStoreF32 { ptr: pa, idx: ik, val: fa });
        let ik2 = m.const_i64(k);
        let fb = m.const_f32(((k + 1) * 2) as f32);
        m.emit(SsaInst::MemStoreF32 { ptr: pb, idx: ik2, val: fb });
    }

    // Test VecBinOp (Add, Sub, Mul) + VecStore + VecLoad + VecHsum on first 4 elements:
    // a[0..4] = [1, 2, 3, 4], b[0..4] = [2, 4, 6, 8]
    // (a + b) * (b - a) = [3, 6, 9, 12] * [1, 2, 3, 4] = [3, 12, 27, 48] -> hsum = 90.0
    let c0 = m.const_i64(0);
    let va0 = m.new_val();
    m.emit(SsaInst::VecLoad { dst: va0, kind: VecKind::F32x4, ptr: pa, idx: c0 });
    let c0b = m.const_i64(0);
    let vb0 = m.new_val();
    m.emit(SsaInst::VecLoad { dst: vb0, kind: VecKind::F32x4, ptr: pb, idx: c0b });
    let vadd = m.new_val();
    m.emit(SsaInst::VecBinOp {
        dst: vadd,
        kind: VecKind::F32x4,
        op: SsaFBinOp::Add,
        lhs: va0,
        rhs: vb0,
    });
    let vsub = m.new_val();
    m.emit(SsaInst::VecBinOp {
        dst: vsub,
        kind: VecKind::F32x4,
        op: SsaFBinOp::Sub,
        lhs: vb0,
        rhs: va0,
    });
    let vmul = m.new_val();
    m.emit(SsaInst::VecBinOp {
        dst: vmul,
        kind: VecKind::F32x4,
        op: SsaFBinOp::Mul,
        lhs: vadd,
        rhs: vsub,
    });
    let c0c = m.const_i64(0);
    m.emit(SsaInst::VecStore { kind: VecKind::F32x4, ptr: pc, idx: c0c, val: vmul });
    let c0d = m.const_i64(0);
    let vrel = m.new_val();
    m.emit(SsaInst::VecLoad { dst: vrel, kind: VecKind::F32x4, ptr: pc, idx: c0d });
    let h90 = m.new_val();
    m.emit(SsaInst::VecHsum { dst: h90, kind: VecKind::F32x4, val: vrel });

    let n16 = m.const_i64(16);
    let dot_res = m.new_val();
    m.emit(SsaInst::Call {
        dst: Some(dot_res),
        callee: "dot_f32x4".to_string(),
        args: vec![pa, pb, n16],
        ret_ty: SsaTy::F32,
    });

    // Return 2992.0 + 90.0 = 3082.0f32 (also exercises `main() -> f32` entry printing!)
    let total = m.new_val();
    m.emit(SsaInst::FBinOp {
        dst: total,
        op: SsaFBinOp::Add,
        ty: SsaTy::F32,
        lhs: dot_res,
        rhs: h90,
    });
    m.term(Terminator::Return(Some(total)));

    let prog = make_program(vec![dot.build(), m.build()]);
    let (stdout, art) = run_ssa_prog(&prog, "neon_f32x4_dot");
    assert_eq!(stdout, "3082.000000\n");

    let dot_rep = &art.fn_codegen["dot_f32x4"];
    assert!(dot_rep.frameless, "dot_f32x4 should compile frameless: {dot_rep:?}");
    assert_eq!(dot_rep.spilled_slots, 0, "dot_f32x4 should have 0 spilled slots");
    assert!(art.asm_listing.contains("fmla.4s"), "expected fmla.4s in asm");
    assert!(art.asm_listing.contains("faddp.4s"), "expected faddp.4s in asm");
}

#[test]
fn live_aapcs64_mixed_fp_abi_callee_saved_d8_d15_and_v128_across_call() {
    // Clobber helper that uses FP/NEON caller-saved regs and returns a*b + c
    let (mut leaf, lp) = FnBuilder::new(
        "mix_leaf",
        vec![
            ("g0", SsaTy::I64),
            ("f0", SsaTy::F32),
            ("g1", SsaTy::I64),
            ("d1", SsaTy::F64),
            ("v2", SsaTy::V128),
        ],
        SsaTy::F64,
    );
    let gsum = leaf.new_val();
    leaf.emit(SsaInst::BinOp { dst: gsum, op: SsaBinOp::Add, lhs: lp[0], rhs: lp[2] });
    let gsum_d = leaf.new_val();
    leaf.emit(SsaInst::FCast { dst: gsum_d, kind: SsaFCastKind::U64ToF64, val: gsum });
    let f0_d = leaf.new_val();
    leaf.emit(SsaInst::FCast { dst: f0_d, kind: SsaFCastKind::F32ToF64, val: lp[1] });
    let vh = leaf.new_val();
    leaf.emit(SsaInst::VecHsum { dst: vh, kind: VecKind::F32x4, val: lp[4] });
    let vh_d = leaf.new_val();
    leaf.emit(SsaInst::FCast { dst: vh_d, kind: SsaFCastKind::F32ToF64, val: vh });
    let s1 = leaf.new_val();
    leaf.emit(SsaInst::FBinOp { dst: s1, op: SsaFBinOp::Add, ty: SsaTy::F64, lhs: gsum_d, rhs: f0_d });
    let s2 = leaf.new_val();
    leaf.emit(SsaInst::FBinOp { dst: s2, op: SsaFBinOp::Add, ty: SsaTy::F64, lhs: s1, rhs: lp[3] });
    let s3 = leaf.new_val();
    leaf.emit(SsaInst::FBinOp { dst: s3, op: SsaFBinOp::Add, ty: SsaTy::F64, lhs: s2, rhs: vh_d });
    leaf.term(Terminator::Return(Some(s3)));

    // Caller holding F32, F64, and V128 slots LIVE ACROSS two calls to `mix_leaf`,
    // forcing callee-saved d8..d15 for F32/F64 and 16-byte stack spill for V128!
    let (mut m, _) = FnBuilder::new("main", vec![], SsaTy::F64);
    let sf32 = m.new_slot(SsaTy::F32);
    let sf64 = m.new_slot(SsaTy::F64);
    let sv128 = m.new_slot(SsaTy::V128);

    let init32 = m.const_f32(1.5);
    m.emit(SsaInst::SlotStore { slot: sf32, val: init32 });
    let init64 = m.const_f64(100.25);
    m.emit(SsaInst::SlotStore { slot: sf64, val: init64 });
    let splat_v = m.const_f32(2.0);
    let vec4 = m.new_val();
    m.emit(SsaInst::VecSplat { dst: vec4, kind: VecKind::F32x4, val: splat_v });
    m.emit(SsaInst::SlotStore { slot: sv128, val: vec4 });

    let g0 = m.const_i64(10);
    let g1 = m.const_i64(20);
    let a_f32 = m.new_val();
    m.emit(SsaInst::SlotLoad { dst: a_f32, slot: sf32, ty: SsaTy::F32 });
    let a_f64 = m.new_val();
    m.emit(SsaInst::SlotLoad { dst: a_f64, slot: sf64, ty: SsaTy::F64 });
    let a_v128 = m.new_val();
    m.emit(SsaInst::SlotLoad { dst: a_v128, slot: sv128, ty: SsaTy::V128 });
    // mix_leaf(10, 1.5, 20, 100.25, [2,2,2,2]) = 30 + 1.5 + 100.25 + 8.0 = 139.75
    let r1 = m.new_val();
    m.emit(SsaInst::Call {
        dst: Some(r1),
        callee: "mix_leaf".to_string(),
        args: vec![g0, a_f32, g1, a_f64, a_v128],
        ret_ty: SsaTy::F64,
    });

    // Read all three slots AFTER the call to verify d8..d15 & V128 stack preservation!
    let b_f32 = m.new_val();
    m.emit(SsaInst::SlotLoad { dst: b_f32, slot: sf32, ty: SsaTy::F32 });
    let b_f64 = m.new_val();
    m.emit(SsaInst::SlotLoad { dst: b_f64, slot: sf64, ty: SsaTy::F64 });
    let b_v128 = m.new_val();
    m.emit(SsaInst::SlotLoad { dst: b_v128, slot: sv128, ty: SsaTy::V128 });
    let b_f32_d = m.new_val();
    m.emit(SsaInst::FCast { dst: b_f32_d, kind: SsaFCastKind::F32ToF64, val: b_f32 });
    let b_vh = m.new_val();
    m.emit(SsaInst::VecHsum { dst: b_vh, kind: VecKind::F32x4, val: b_v128 });
    let b_vh_d = m.new_val();
    m.emit(SsaInst::FCast { dst: b_vh_d, kind: SsaFCastKind::F32ToF64, val: b_vh });

    // Total = 139.75 + 1.5 + 100.25 + 8.0 = 249.5
    let t1 = m.new_val();
    m.emit(SsaInst::FBinOp { dst: t1, op: SsaFBinOp::Add, ty: SsaTy::F64, lhs: r1, rhs: b_f32_d });
    let t2 = m.new_val();
    m.emit(SsaInst::FBinOp { dst: t2, op: SsaFBinOp::Add, ty: SsaTy::F64, lhs: t1, rhs: b_f64 });
    let t3 = m.new_val();
    m.emit(SsaInst::FBinOp { dst: t3, op: SsaFBinOp::Add, ty: SsaTy::F64, lhs: t2, rhs: b_vh_d });
    m.term(Terminator::Return(Some(t3)));

    let prog = make_program(vec![leaf.build(), m.build()]);
    let (stdout, art) = run_ssa_prog(&prog, "aapcs64_fp_abi");
    assert_eq!(stdout, "249.500000\n");
    assert!(
        art.asm_listing.contains("stp d8, d9"),
        "expected callee-saved d8/d9 pair save in main:\n{}",
        art.asm_listing
    );
}

#[test]
fn live_fused_fcmp_branch_with_nan() {
    // Test fused FCmp + Terminator::Branch:
    // if (NaN < 1.0) -> return 999 else -> return 42
    let (mut m, _) = FnBuilder::new("main", vec![], SsaTy::I64);
    let nan_v = m.const_f64(f64::NAN);
    let one_v = m.const_f64(1.0);
    let cmp_v = m.new_val();
    m.emit(SsaInst::FCmp {
        dst: cmp_v,
        op: SsaFCmpOp::Lt,
        ty: SsaTy::F64,
        lhs: nan_v,
        rhs: one_v,
    });
    let then_bb = m.new_block(false);
    let else_bb = m.new_block(false);
    m.term(Terminator::Branch {
        cond: cmp_v,
        then_bb,
        then_args: vec![],
        else_bb,
        else_args: vec![],
    });

    m.switch(then_bb);
    let bad = m.const_i64(999);
    m.term(Terminator::Return(Some(bad)));

    m.switch(else_bb);
    let good = m.const_i64(42);
    m.term(Terminator::Return(Some(good)));

    let prog = make_program(vec![m.build()]);
    let (stdout, _) = run_ssa_prog(&prog, "fused_fcmp_nan");
    assert_eq!(stdout, "42\n");
}

#[test]
fn rejects_avx_wide_vectors_cleanly() {
    let (mut m, _) = FnBuilder::new("main", vec![], SsaTy::Void);
    let f = m.const_f32(1.0);
    let v = m.new_val();
    m.emit(SsaInst::VecSplat { dst: v, kind: VecKind::F32x8, val: f });
    m.term(Terminator::Return(None));

    let prog = make_program(vec![m.build()]);
    let err = compile_ssa_arm64(&prog, "avx_err").err().expect("expected error");
    assert!(err.contains("AVX2/AVX-512"), "unexpected error: {err}");
}

#[test]
fn live_loop_64bit_const_hoisting_and_diag() {
    // Inner FNV-1a + Murmur3 constant loop:
    //   h = 0xcbf29ce484222325
    //   for i in 0..16 { h = ((h ^ i) * 0x100000001b3) ^ ((h >> 33) * 0xff51afd7ed558ccd) }
    // Both 64-bit constants (one defined inside loop, one defined outside loop in entry block!)
    // MUST be hoisted into prologue registers with ZERO movz/movk rematerializations in the loop!
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;
    const MURMUR_K: u64 = 0xff51afd7ed558ccd;

    let (mut m, _) = FnBuilder::new("main", vec![], SsaTy::I64);
    let h_slot = m.new_slot(SsaTy::I64);
    let i_slot = m.new_slot(SsaTy::I64);
    let h0 = m.const_i64(FNV_OFFSET);
    let i0 = m.const_i64(0);
    let murmur_outer = m.const_i64(MURMUR_K);
    m.emit(SsaInst::SlotStore { slot: h_slot, val: h0 });
    m.emit(SsaInst::SlotStore { slot: i_slot, val: i0 });

    let hdr = m.new_block(true);
    let body = m.new_block(false);
    let exit = m.new_block(false);
    m.term(Terminator::Jump { target: hdr, args: vec![] });

    m.switch(hdr);
    let iv = m.new_val();
    m.emit(SsaInst::SlotLoad { dst: iv, slot: i_slot, ty: SsaTy::I64 });
    let lim = m.const_i64(16);
    let cond = m.new_val();
    m.emit(SsaInst::BinOp { dst: cond, op: SsaBinOp::Lt, lhs: iv, rhs: lim });
    m.term(Terminator::Branch {
        cond,
        then_bb: body,
        then_args: vec![],
        else_bb: exit,
        else_args: vec![],
    });

    m.switch(body);
    let hv = m.new_val();
    m.emit(SsaInst::SlotLoad { dst: hv, slot: h_slot, ty: SsaTy::I64 });
    let iv_b = m.new_val();
    m.emit(SsaInst::SlotLoad { dst: iv_b, slot: i_slot, ty: SsaTy::I64 });
    let x1 = m.new_val();
    m.emit(SsaInst::BinOp { dst: x1, op: SsaBinOp::BitXor, lhs: hv, rhs: iv_b });
    let fnv_inner = m.const_i64(FNV_PRIME);
    let m1 = m.new_val();
    m.emit(SsaInst::BinOp { dst: m1, op: SsaBinOp::Mul, lhs: x1, rhs: fnv_inner });
    let sh = m.const_i64(33);
    let sr = m.new_val();
    m.emit(SsaInst::BinOp { dst: sr, op: SsaBinOp::Shr, lhs: hv, rhs: sh });
    let m2 = m.new_val();
    m.emit(SsaInst::BinOp { dst: m2, op: SsaBinOp::Mul, lhs: sr, rhs: murmur_outer });
    let h_next = m.new_val();
    m.emit(SsaInst::BinOp { dst: h_next, op: SsaBinOp::BitXor, lhs: m1, rhs: m2 });
    m.emit(SsaInst::SlotStore { slot: h_slot, val: h_next });
    let one = m.const_i64(1);
    let i_next = m.new_val();
    m.emit(SsaInst::BinOp { dst: i_next, op: SsaBinOp::Add, lhs: iv_b, rhs: one });
    m.emit(SsaInst::SlotStore { slot: i_slot, val: i_next });
    m.term(Terminator::Jump { target: hdr, args: vec![] });

    m.switch(exit);
    let h_out = m.new_val();
    m.emit(SsaInst::SlotLoad { dst: h_out, slot: h_slot, ty: SsaTy::I64 });
    m.term(Terminator::Return(Some(h_out)));

    let prog = make_program(vec![m.build()]);
    let (stdout, art) = run_ssa_prog(&prog, "arm64_loop_const_hoist");

    let mut expected = FNV_OFFSET;
    for i in 0..16u64 {
        let m1 = (expected ^ i).wrapping_mul(FNV_PRIME);
        let m2 = (expected >> 33).wrapping_mul(MURMUR_K);
        expected = m1 ^ m2;
    }
    assert_eq!(stdout, format!("{expected}\n"));

    let rep = &art.fn_codegen["main"];
    assert_eq!(rep.loops.len(), 1, "expected 1 natural loop");
    let lp = &rep.loops[0];
    assert_eq!(lp.const_remat_count, 0, "64-bit constants must be hoisted out of loop");
    assert!(lp.insts > 0 && lp.bytes == lp.insts * 4);
    assert!(lp.peak_gpr_pressure >= 4);
    assert_eq!(lp.live_across.len(), 2);

    // Verify zero `movk` inside the loop body in the rendered ARM64 assembly!
    let main_asm = art.asm_listing.split("\nmain:\n").nth(1).expect("main asm");
    let loop_hdr_pos = main_asm.find("\n.L").expect("first local label");
    // Skip entry block label `.L...:` to find the loop header label
    let after_first = &main_asm[loop_hdr_pos + 1..];
    let second_lbl_pos = after_first.find("\n.L").expect("loop header label");
    let loop_and_after = &after_first[second_lbl_pos..];
    assert!(
        !loop_and_after.contains("movk "),
        "unexpected movk inside loop body:\n{main_asm}"
    );
}

#[test]
fn parallel_moves_reject_duplicate_destinations() {
    let mut a = Asm::new();
    // Valid cycle and distinct destinations succeed
    assert!(emit_parallel_reg_moves(&mut a, &[(1, 2), (2, 1), (3, 0)], false).is_ok());
    assert!(emit_parallel_fp_moves(&mut a, &[(0, 1), (1, 0), (2, 3)], false).is_ok());

    // Duplicate GPR destination (both non-self and colliding with self-move) must fail loudly
    let err1 = emit_parallel_reg_moves(&mut a, &[(1, 0), (1, 2)], false).unwrap_err();
    assert!(err1.contains("duplicate ARM64 GPR destination x1"), "got: {err1}");
    let err2 = emit_parallel_reg_moves(&mut a, &[(1, 1), (1, 3)], false).unwrap_err();
    assert!(err2.contains("duplicate ARM64 GPR destination x1"), "got: {err2}");

    // Duplicate FP destination must fail loudly
    let err3 = emit_parallel_fp_moves(&mut a, &[(2, 0), (2, 3)], false).unwrap_err();
    assert!(err3.contains("duplicate ARM64 FP destination v2"), "got: {err3}");
    let err4 = emit_parallel_fp_moves(&mut a, &[(2, 2), (2, 5)], false).unwrap_err();
    assert!(err4.contains("duplicate ARM64 FP destination v2"), "got: {err4}");
}

#[test]
fn entry_param_overwritten_before_read_does_not_clobber_live_param() {
    // SSA fn `overwrite_in_branch(x, y, c)`:
    // bb0 stores x->s0 (overwritten before any read!), y->s1 (live), c->s2 (live), branches on c.
    // bb1 overwrites s0=100, returns s0+s1. bb2 returns s1.
    // Previously s0 had span (0,0,0) and s1 had (0,1,end), colliding on x1!
    let (mut f, ps) = FnBuilder::new(
        "overwrite_in_branch",
        vec![("x", SsaTy::I64), ("y", SsaTy::I64), ("c", SsaTy::I64)],
        SsaTy::I64,
    );
    let sx = f.new_slot(SsaTy::I64);
    let sy = f.new_slot(SsaTy::I64);
    let sc = f.new_slot(SsaTy::I64);
    f.emit(SsaInst::SlotStore { slot: sx, val: ps[0] });
    f.emit(SsaInst::SlotStore { slot: sy, val: ps[1] });
    f.emit(SsaInst::SlotStore { slot: sc, val: ps[2] });
    let cv = f.new_val();
    f.emit(SsaInst::SlotLoad { dst: cv, slot: sc, ty: SsaTy::I64 });
    let bb1 = f.new_block(false);
    let bb2 = f.new_block(false);
    f.term(Terminator::Branch {
        cond: cv,
        then_bb: bb1,
        then_args: vec![],
        else_bb: bb2,
        else_args: vec![],
    });
    f.switch(bb1);
    let k100 = f.const_i64(100);
    f.emit(SsaInst::SlotStore { slot: sx, val: k100 });
    let xv = f.new_val();
    let yv1 = f.new_val();
    let sum = f.new_val();
    f.emit(SsaInst::SlotLoad { dst: xv, slot: sx, ty: SsaTy::I64 });
    f.emit(SsaInst::SlotLoad { dst: yv1, slot: sy, ty: SsaTy::I64 });
    f.emit(SsaInst::BinOp { dst: sum, op: SsaBinOp::Add, lhs: xv, rhs: yv1 });
    f.term(Terminator::Return(Some(sum)));
    f.switch(bb2);
    let yv2 = f.new_val();
    f.emit(SsaInst::SlotLoad { dst: yv2, slot: sy, ty: SsaTy::I64 });
    f.term(Terminator::Return(Some(yv2)));

    let (mut m, _) = FnBuilder::new("main", vec![], SsaTy::I64);
    let a1 = m.const_i64(777);
    let b1 = m.const_i64(888);
    let c0 = m.const_i64(0);
    let c1 = m.const_i64(1);
    let r0 = m.new_val();
    m.emit(SsaInst::Call {
        dst: Some(r0),
        callee: "overwrite_in_branch".into(),
        args: vec![a1, b1, c0],
        ret_ty: SsaTy::I64,
    });
    let r1 = m.new_val();
    m.emit(SsaInst::Call {
        dst: Some(r1),
        callee: "overwrite_in_branch".into(),
        args: vec![a1, b1, c1],
        ret_ty: SsaTy::I64,
    });
    let k10000 = m.const_i64(10000);
    let hi = m.new_val();
    let tot = m.new_val();
    m.emit(SsaInst::BinOp { dst: hi, op: SsaBinOp::Mul, lhs: r0, rhs: k10000 });
    m.emit(SsaInst::BinOp { dst: tot, op: SsaBinOp::Add, lhs: hi, rhs: r1 });
    m.term(Terminator::Return(Some(tot)));

    let prog = make_program(vec![f.build(), m.build()]);
    let (stdout, _) = run_ssa_prog(&prog, "arm64_overwrite_before_read");
    assert_eq!(stdout, format!("{}\n", 888 * 10000 + 988));
}

#[test]
fn darwin_packed_vs_linux_8byte_c_abi_stack_slot_rules() {
    use flint_ir::{CAbiArg, CStructAbi};

    // Scalars: Darwin packs to natural size/alignment; Linux uses 8-byte slots (16B for V128).
    let u8_arg = CAbiArg::Scalar(SsaTy::I64, 1);
    let u16_arg = CAbiArg::Scalar(SsaTy::I64, 2);
    let u32_arg = CAbiArg::Scalar(SsaTy::I64, 4);
    let f32_arg = CAbiArg::Scalar(SsaTy::F32, 4);
    let u64_arg = CAbiArg::Scalar(SsaTy::I64, 8);
    let f64_arg = CAbiArg::Scalar(SsaTy::F64, 8);
    let v128_arg = CAbiArg::Scalar(SsaTy::V128, 16);

    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&u8_arg, true), (1, 1));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&u16_arg, true), (2, 2));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&u32_arg, true), (4, 4));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&f32_arg, true), (4, 4));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&u64_arg, true), (8, 8));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&f64_arg, true), (8, 8));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&v128_arg, true), (16, 16));

    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&u8_arg, false), (8, 8));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&u16_arg, false), (8, 8));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&u32_arg, false), (8, 8));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&f32_arg, false), (8, 8));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&u64_arg, false), (8, 8));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&f64_arg, false), (8, 8));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&v128_arg, false), (16, 16));

    // HFAs: Darwin packs f32 HFAs at 4-byte alignment & 4*count size; Linux rounds to 8-byte slots.
    let hfa3f = CAbiArg::Struct(CStructAbi {
        c_size: 12,
        c_align: 4,
        hfa: Some((false, 3)),
        sysv_classes: vec![],
    });
    let hfa2d = CAbiArg::Struct(CStructAbi {
        c_size: 16,
        c_align: 8,
        hfa: Some((true, 2)),
        sysv_classes: vec![],
    });
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&hfa3f, true), (4, 12));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&hfa3f, false), (8, 16));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&hfa2d, true), (8, 16));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&hfa2d, false), (8, 16));

    // Small non-HFA structs (<= 16B): both Darwin and Linux align to 8 bytes and advance by 8-byte multiples.
    let s2 = CAbiArg::Struct(CStructAbi {
        c_size: 2,
        c_align: 1,
        hfa: None,
        sysv_classes: vec![],
    });
    let s12 = CAbiArg::Struct(CStructAbi {
        c_size: 12,
        c_align: 4,
        hfa: None,
        sysv_classes: vec![],
    });
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&s2, true), (8, 8));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&s2, false), (8, 8));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&s12, true), (8, 16));
    assert_eq!(emit_fn::arm64_c_abi_stack_slot(&s12, false), (8, 16));
}
