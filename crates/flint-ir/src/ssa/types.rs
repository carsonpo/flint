//! General-purpose block-parameter SSA IR, post-pass verifier, and optimizer.
//! Shared across all backends (`wasm32`, `arm64`, `x86-64`).

use flint_check::Ty;
use flint_syntax::Expr;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsaTy {
    I64,  // 64-bit integer scalar (u8/u32/u64/usize/i64/bool)
    F32,  // IEEE-754 single-precision float
    F64,  // IEEE-754 double-precision float
    Ptr,  // memory pointer (i32 on wasm32, 64-bit reg on arm64/x86-64)
    V128, // 128-bit SIMD vector (u8x16 / u8x16Mask / f32x4)
    V256, // 256-bit AVX2 vector (f32x8 / f64x4 / u8x32)
    V512, // 512-bit AVX-512 vector (f32x16 / f64x8 / u8x64)
    Void,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsaFBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    Avg,
    BitOr,
    BitAnd,
    BitXor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsaFCmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsaFUnaryOp {
    Neg,
    Abs,
    Sqrt,
    Floor,
    Ceil,
    Round,
    Trunc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicWidth {
    W32,
    W64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicOrdering {
    Acquire,
    Release,
    SeqCst,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsaFCastKind {
    U64ToF32,
    U64ToF64,
    I64ToF32,
    I64ToF64,
    F32ToU64,
    F64ToU64,
    F32ToI64,
    F64ToI64,
    F32ToF64,
    F64ToF32,
    F32ToBits,
    BitsToF32,
    F64ToBits,
    BitsToF64,
}

impl SsaFCastKind {
    pub fn dst_ty(self) -> SsaTy {
        match self {
            SsaFCastKind::U64ToF32
            | SsaFCastKind::I64ToF32
            | SsaFCastKind::F64ToF32
            | SsaFCastKind::BitsToF32 => SsaTy::F32,
            SsaFCastKind::U64ToF64
            | SsaFCastKind::I64ToF64
            | SsaFCastKind::F32ToF64
            | SsaFCastKind::BitsToF64 => SsaTy::F64,
            SsaFCastKind::F32ToU64
            | SsaFCastKind::F64ToU64
            | SsaFCastKind::F32ToI64
            | SsaFCastKind::F64ToI64
            | SsaFCastKind::F32ToBits
            | SsaFCastKind::F64ToBits => SsaTy::I64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecKind {
    U8x16,
    I16x8,
    F32x4,
    F32x8,
    F32x16,
    F64x2,
    F64x4,
    F64x8,
    U8x32,
    U8x64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuFeatureKind {
    Avx2,
    Avx512,
}

impl VecKind {
    pub fn ssa_ty(self) -> SsaTy {
        match self {
            VecKind::U8x16 | VecKind::I16x8 | VecKind::F32x4 | VecKind::F64x2 => SsaTy::V128,
            VecKind::F32x8 | VecKind::F64x4 | VecKind::U8x32 => SsaTy::V256,
            VecKind::F32x16 | VecKind::F64x8 | VecKind::U8x64 => SsaTy::V512,
        }
    }

    pub fn elem_ty(self) -> SsaTy {
        match self {
            VecKind::F32x4 | VecKind::F32x8 | VecKind::F32x16 => SsaTy::F32,
            VecKind::F64x2 | VecKind::F64x4 | VecKind::F64x8 => SsaTy::F64,
            VecKind::U8x16 | VecKind::I16x8 | VecKind::U8x32 | VecKind::U8x64 => SsaTy::I64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsaBinOp {
    Add,
    Sub,
    Mul,
    UMulHi,
    UDiv,
    URem,
    SDiv,
    SRem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    AShr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    SLt,
    SLe,
    SGt,
    SGe,
}

#[derive(Debug, Clone)]
pub enum SsaInst {
    ConstI64 { dst: ValId, val: u64 },
    ConstF32 { dst: ValId, bits: u32 },
    ConstF64 { dst: ValId, bits: u64 },
    StrPtr { dst: ValId, str_idx: u32 },
    Alloca { dst: ValId, bytes: u32 },
    Alloc { dst: ValId, size: ValId },
    /// Zero-initialized heap allocation (`calloc(count, elem_size)` / WASM bump + `memory.fill 0`).
    AllocZero { dst: ValId, count: ValId, elem_size: ValId },
    /// Bulk non-overlapping byte copy (`memcpy(dst_ptr, src_ptr, bytes)` / WASM `memory.copy`).
    MemCopy { dst_ptr: ValId, src_ptr: ValId, bytes: ValId },
    /// Bulk byte fill (`memset(dst_ptr, byte_val, bytes)` / WASM `memory.fill`).
    MemSet { dst_ptr: ValId, byte_val: ValId, bytes: ValId },
    Free { ptr: ValId },
    BinOp { dst: ValId, op: SsaBinOp, lhs: ValId, rhs: ValId },
    FBinOp { dst: ValId, op: SsaFBinOp, ty: SsaTy, lhs: ValId, rhs: ValId },
    FCmp { dst: ValId, op: SsaFCmpOp, ty: SsaTy, lhs: ValId, rhs: ValId },
    FUnary { dst: ValId, op: SsaFUnaryOp, ty: SsaTy, val: ValId },
    FMadd { dst: ValId, ty: SsaTy, a: ValId, b: ValId, c: ValId },
    FCast { dst: ValId, kind: SsaFCastKind, val: ValId },
    Not { dst: ValId, val: ValId },
    /// Pure branchless conditional select: `dst = if cond != 0 { if_true } else { if_false }`.
    /// Both operands MUST already be pure/non-trapping values (never speculative loads/divisions!).
    Select { dst: ValId, cond: ValId, if_true: ValId, if_false: ValId },
    FSelect { dst: ValId, ty: SsaTy, cond: ValId, if_true: ValId, if_false: ValId },
    SlotLoad { dst: ValId, slot: SlotId, ty: SsaTy },
    SlotStore { slot: SlotId, val: ValId },
    MemLoadU8 { dst: ValId, ptr: ValId, idx: ValId },
    MemLoadU16 { dst: ValId, ptr: ValId, idx: ValId },
    MemLoadU32 { dst: ValId, ptr: ValId, idx: ValId },
    MemLoadU64 { dst: ValId, ptr: ValId, idx: ValId },
    MemLoadF32 { dst: ValId, ptr: ValId, idx: ValId },
    MemLoadF64 { dst: ValId, ptr: ValId, idx: ValId },
    MemStoreU8 { ptr: ValId, idx: ValId, val: ValId },
    MemStoreU16 { ptr: ValId, idx: ValId, val: ValId },
    MemStoreU32 { ptr: ValId, idx: ValId, val: ValId },
    MemStoreU64 { ptr: ValId, idx: ValId, val: ValId },
    MemStoreF32 { ptr: ValId, idx: ValId, val: ValId },
    MemStoreF64 { ptr: ValId, idx: ValId, val: ValId },
    SimdSplatU8 { dst: ValId, byte: ValId },
    SimdLoad16 { dst: ValId, ptr: ValId, idx: ValId },
    SimdEq16 { dst: ValId, a: ValId, b: ValId },
    SimdCountMask16 { dst: ValId, mask: ValId },
    SimdAnyNonzero16 { dst: ValId, val: ValId },
    /// 16-byte table lookup (`tbl` ARM64, `pshufb` x86-64 SSSE3, `i8x16.swizzle` WASM128).
    SimdSwizzle16 { dst: ValId, val: ValId, idx: ValId },
    /// Concatenate `(hi : lo)` and extract 16 bytes at offset `imm` (`0..=16`).
    SimdAlignr16 { dst: ValId, hi: ValId, lo: ValId, imm: u8 },
    VecSplat { dst: ValId, kind: VecKind, val: ValId },
    VecLoad { dst: ValId, kind: VecKind, ptr: ValId, idx: ValId },
    VecStore { kind: VecKind, ptr: ValId, idx: ValId, val: ValId },
    VecBinOp { dst: ValId, kind: VecKind, op: SsaFBinOp, lhs: ValId, rhs: ValId },
    /// Signed arithmetic right shift per lane (`i16x8.shr_s`).
    VecShrS { dst: ValId, kind: VecKind, val: ValId, shift: ValId },
    /// Saturating signed `i16x8` + `i16x8` -> unsigned `u8x16` pack (`sqxtun`/`packuswb`/`i8x16.narrow_i16x8_u`).
    VecPackU8Sat { dst: ValId, lo: ValId, hi: ValId },
    VecFma { dst: ValId, kind: VecKind, acc: ValId, a: ValId, b: ValId },
    VecHsum { dst: ValId, kind: VecKind, val: ValId },
    VecCountEq { dst: ValId, kind: VecKind, a: ValId, b: ValId },
    VecEqMask { dst: ValId, kind: VecKind, a: ValId, b: ValId },
    VecMoveMask { dst: ValId, kind: VecKind, val: ValId },
    VecAnyNonzero { dst: ValId, kind: VecKind, val: ValId },
    Ctz64 { dst: ValId, val: ValId },
    /// Hardware atomic memory operations (ARM64 `ldar`/`stlr`/`ldaxr`/`stlxr`, x86-64 `lock xadd`/`lock cmpxchg`/`xchg`, WASM32 linear mem).
    AtomicLoad { dst: ValId, ptr: ValId, width: AtomicWidth, ord: AtomicOrdering },
    AtomicStore { ptr: ValId, val: ValId, width: AtomicWidth, ord: AtomicOrdering },
    AtomicFetchAdd { dst: ValId, ptr: ValId, val: ValId, width: AtomicWidth, ord: AtomicOrdering },
    AtomicFetchSub { dst: ValId, ptr: ValId, val: ValId, width: AtomicWidth, ord: AtomicOrdering },
    AtomicSwap { dst: ValId, ptr: ValId, val: ValId, width: AtomicWidth, ord: AtomicOrdering },
    AtomicCas { dst: ValId, ptr: ValId, expected: ValId, desired: ValId, width: AtomicWidth, ord: AtomicOrdering },
    /// Runtime CPUID/XGETBV feature query (`Cpu.has_avx2()` / `Cpu.has_avx512()`).
    CpuFeature { dst: ValId, feature: CpuFeatureKind },
    Call { dst: Option<ValId>, callee: String, args: Vec<ValId>, ret_ty: SsaTy },
    /// Indirect C-ABI function pointer call (`Ffi.call*`, e.g. via `dlsym`).
    CallIndirect { dst: Option<ValId>, fn_ptr: ValId, args: Vec<ValId>, ret_ty: SsaTy },
    /// Load runtime address of a compiled Flint function or imported C symbol (`adrp+add` / `lea rip`).
    FnAddr { dst: ValId, callee: String },
    /// Direct C-ABI call with full AAPCS64 / SysV AMD64 struct-by-value marshaling.
    CallC {
        dst: Option<ValId>,
        callee: String,
        args: Vec<ValId>,
        arg_abis: Vec<CAbiArg>,
        ret_abi: CAbiArg,
        ret_ptr: Option<ValId>,
    },
    /// Indirect C-ABI call through a function pointer with full AAPCS64 / SysV AMD64 struct-by-value marshaling.
    CallIndirectC {
        dst: Option<ValId>,
        fn_ptr: ValId,
        args: Vec<ValId>,
        arg_abis: Vec<CAbiArg>,
        ret_abi: CAbiArg,
        ret_ptr: Option<ValId>,
    },
    /// Compile-time target OS identifier (`1` = macOS ARM64, `2` = Linux x86-64, `0` = WASM32).
    TargetOs { dst: ValId },
    /// Runtime `check cond` assertion (traps / aborts if `cond == 0`).
    Check { cond: ValId, id: u32 },
    /// Monotonic clock in nanoseconds (`Clock.now_ns()`).
    ClockNowNs { dst: ValId },
    /// Print unsigned 64-bit integer + newline to stdout (`Fs.print_u64(val)`).
    PrintU64 { val: ValId },
    /// Print 64-bit IEEE-754 float + newline to stdout (`Fs.print_f64(val)`).
    PrintF64 { val: ValId },
    /// Write raw UTF-8 string bytes `[ptr..ptr+len]` to stdout (`Fs.print_str(s)`).
    PrintStr { ptr: ValId, len: ValId },
    /// Return C-string pointer to `argv[1]` (`Args.file_path()`).
    ArgvPath { dst: ValId },
    /// Parse optional `argv[2]` thread count (`Args.threads()`, default 1, clamped 1..=64).
    ArgvThreads { dst: ValId },
    /// Memory-map file at NUL-terminated `path_ptr`, writing `[ptr, len]` into 16-byte `out_pair_ptr`.
    MmapFile { out_pair_ptr: ValId, path_ptr: ValId },
    /// Execute `count` parallel slice jobs in `jobs_ptr` (each job is 4 x u64: `[arg0, arg1, arg2, out_ptr]`),
    /// invoking the actual SSA-compiled function `callee(arg0, arg1, arg2) -> u64` and storing the result to `*out_ptr`.
    RunSliceJobs { callee: String, jobs_ptr: ValId, count: ValId },
    /// Spawn a POSIX pthread executing outlined worker `callee(env_ptr) -> i64`, returning `pthread_t` handle.
    SpawnThread { dst_tid: ValId, callee: String, env_ptr: ValId },
    /// Join a previously spawned pthread handle `tid`.
    JoinThread { tid: ValId },
}

impl SsaInst {
    pub fn dst(&self) -> Option<(ValId, SsaTy)> {
        match self {
            SsaInst::ConstI64 { dst, .. }
            | SsaInst::Alloc { dst, .. }
            | SsaInst::AllocZero { dst, .. }
            | SsaInst::BinOp { dst, .. }
            | SsaInst::FCmp { dst, .. }
            | SsaInst::Not { dst, .. }
            | SsaInst::Select { dst, .. }
            | SsaInst::MemLoadU8 { dst, .. }
            | SsaInst::MemLoadU16 { dst, .. }
            | SsaInst::MemLoadU32 { dst, .. }
            | SsaInst::MemLoadU64 { dst, .. }
            | SsaInst::AtomicLoad { dst, .. }
            | SsaInst::AtomicFetchAdd { dst, .. }
            | SsaInst::AtomicFetchSub { dst, .. }
            | SsaInst::AtomicSwap { dst, .. }
            | SsaInst::AtomicCas { dst, .. }
            | SsaInst::SimdCountMask16 { dst, .. }
            | SsaInst::SimdAnyNonzero16 { dst, .. }
            | SsaInst::VecCountEq { dst, .. }
            | SsaInst::VecEqMask { dst, .. }
            | SsaInst::VecMoveMask { dst, .. }
            | SsaInst::VecAnyNonzero { dst, .. }
            | SsaInst::Ctz64 { dst, .. }
            | SsaInst::CpuFeature { dst, .. }
            | SsaInst::ClockNowNs { dst }
            | SsaInst::ArgvThreads { dst }
            | SsaInst::TargetOs { dst }
            | SsaInst::SpawnThread { dst_tid: dst, .. } => Some((*dst, SsaTy::I64)),
            SsaInst::ConstF32 { dst, .. } | SsaInst::MemLoadF32 { dst, .. } => {
                Some((*dst, SsaTy::F32))
            }
            SsaInst::ConstF64 { dst, .. } | SsaInst::MemLoadF64 { dst, .. } => {
                Some((*dst, SsaTy::F64))
            }
            SsaInst::FBinOp { dst, ty, .. }
            | SsaInst::FUnary { dst, ty, .. }
            | SsaInst::FMadd { dst, ty, .. }
            | SsaInst::FSelect { dst, ty, .. } => Some((*dst, *ty)),
            SsaInst::FCast { dst, kind, .. } => Some((*dst, kind.dst_ty())),
            SsaInst::VecSplat { dst, kind, .. }
            | SsaInst::VecLoad { dst, kind, .. }
            | SsaInst::VecBinOp { dst, kind, .. }
            | SsaInst::VecShrS { dst, kind, .. }
            | SsaInst::VecFma { dst, kind, .. } => Some((*dst, kind.ssa_ty())),
            SsaInst::VecHsum { dst, kind, .. } => Some((*dst, kind.elem_ty())),
            SsaInst::StrPtr { dst, .. }
            | SsaInst::Alloca { dst, .. }
            | SsaInst::ArgvPath { dst } => Some((*dst, SsaTy::Ptr)),
            SsaInst::FnAddr { dst, .. } => Some((*dst, SsaTy::I64)),
            SsaInst::SlotLoad { dst, ty, .. } => Some((*dst, *ty)),
            SsaInst::SimdSplatU8 { dst, .. }
            | SsaInst::SimdLoad16 { dst, .. }
            | SsaInst::SimdEq16 { dst, .. }
            | SsaInst::SimdSwizzle16 { dst, .. }
            | SsaInst::SimdAlignr16 { dst, .. }
            | SsaInst::VecPackU8Sat { dst, .. } => Some((*dst, SsaTy::V128)),
            SsaInst::Call { dst: Some(d), ret_ty, .. }
            | SsaInst::CallIndirect { dst: Some(d), ret_ty, .. } => Some((*d, *ret_ty)),
            SsaInst::CallC { dst: Some(d), ret_abi: CAbiArg::Scalar(ret_ty, _), .. }
            | SsaInst::CallIndirectC { dst: Some(d), ret_abi: CAbiArg::Scalar(ret_ty, _), .. } => {
                Some((*d, *ret_ty))
            }
            SsaInst::Call { dst: None, .. }
            | SsaInst::CallIndirect { dst: None, .. }
            | SsaInst::CallC { .. }
            | SsaInst::CallIndirectC { .. }
            | SsaInst::MemCopy { .. }
            | SsaInst::MemSet { .. }
            | SsaInst::Free { .. }
            | SsaInst::SlotStore { .. }
            | SsaInst::MemStoreU8 { .. }
            | SsaInst::MemStoreU16 { .. }
            | SsaInst::MemStoreU32 { .. }
            | SsaInst::MemStoreU64 { .. }
            | SsaInst::MemStoreF32 { .. }
            | SsaInst::MemStoreF64 { .. }
            | SsaInst::VecStore { .. }
            | SsaInst::AtomicStore { .. }
            | SsaInst::Check { .. }
            | SsaInst::PrintU64 { .. }
            | SsaInst::PrintF64 { .. }
            | SsaInst::PrintStr { .. }
            | SsaInst::MmapFile { .. }
            | SsaInst::RunSliceJobs { .. }
            | SsaInst::JoinThread { .. } => None,
        }
    }

    pub fn uses(&self) -> Vec<ValId> {
        match self {
            SsaInst::ConstI64 { .. }
            | SsaInst::ConstF32 { .. }
            | SsaInst::ConstF64 { .. }
            | SsaInst::StrPtr { .. }
            | SsaInst::FnAddr { .. }
            | SsaInst::Alloca { .. }
            | SsaInst::SlotLoad { .. }
            | SsaInst::ClockNowNs { .. }
            | SsaInst::ArgvPath { .. }
            | SsaInst::ArgvThreads { .. } => Vec::new(),
            SsaInst::BinOp { lhs, rhs, .. }
            | SsaInst::FBinOp { lhs, rhs, .. }
            | SsaInst::FCmp { lhs, rhs, .. }
            | SsaInst::VecBinOp { lhs, rhs, .. }
            | SsaInst::VecShrS { val: lhs, shift: rhs, .. }
            | SsaInst::SimdEq16 { a: lhs, b: rhs, .. }
            | SsaInst::SimdSwizzle16 { val: lhs, idx: rhs, .. }
            | SsaInst::SimdAlignr16 { hi: lhs, lo: rhs, .. }
            | SsaInst::VecPackU8Sat { lo: lhs, hi: rhs, .. }
            | SsaInst::VecCountEq { a: lhs, b: rhs, .. }
            | SsaInst::VecEqMask { a: lhs, b: rhs, .. }
            | SsaInst::AtomicStore { ptr: lhs, val: rhs, .. }
            | SsaInst::AtomicFetchAdd { ptr: lhs, val: rhs, .. }
            | SsaInst::AtomicFetchSub { ptr: lhs, val: rhs, .. }
            | SsaInst::AtomicSwap { ptr: lhs, val: rhs, .. } => vec![*lhs, *rhs],
            SsaInst::AtomicLoad { ptr, .. } => vec![*ptr],
            SsaInst::AtomicCas { ptr, expected, desired, .. } => vec![*ptr, *expected, *desired],
            SsaInst::AllocZero { count, elem_size, .. } => vec![*count, *elem_size],
            SsaInst::MemCopy { dst_ptr, src_ptr, bytes } => vec![*dst_ptr, *src_ptr, *bytes],
            SsaInst::MemSet { dst_ptr, byte_val, bytes } => vec![*dst_ptr, *byte_val, *bytes],
            SsaInst::Alloc { size: val, .. }
            | SsaInst::Free { ptr: val }
            | SsaInst::Not { val, .. }
            | SsaInst::FUnary { val, .. }
            | SsaInst::FCast { val, .. }
            | SsaInst::SlotStore { val, .. }
            | SsaInst::SimdSplatU8 { byte: val, .. }
            | SsaInst::SimdCountMask16 { mask: val, .. }
            | SsaInst::SimdAnyNonzero16 { val, .. }
            | SsaInst::VecMoveMask { val, .. }
            | SsaInst::VecAnyNonzero { val, .. }
            | SsaInst::Ctz64 { val, .. }
            | SsaInst::VecSplat { val, .. }
            | SsaInst::VecHsum { val, .. }
            | SsaInst::Check { cond: val, .. }
            | SsaInst::PrintU64 { val }
            | SsaInst::PrintF64 { val }
            | SsaInst::SpawnThread { env_ptr: val, .. }
            | SsaInst::JoinThread { tid: val } => vec![*val],
            SsaInst::PrintStr { ptr, len } => vec![*ptr, *len],
            SsaInst::MemLoadU8 { ptr, idx, .. }
            | SsaInst::MemLoadU16 { ptr, idx, .. }
            | SsaInst::MemLoadU32 { ptr, idx, .. }
            | SsaInst::MemLoadU64 { ptr, idx, .. }
            | SsaInst::MemLoadF32 { ptr, idx, .. }
            | SsaInst::MemLoadF64 { ptr, idx, .. }
            | SsaInst::SimdLoad16 { ptr, idx, .. }
            | SsaInst::VecLoad { ptr, idx, .. } => vec![*ptr, *idx],
            SsaInst::MmapFile { out_pair_ptr, path_ptr } => vec![*out_pair_ptr, *path_ptr],
            SsaInst::RunSliceJobs { jobs_ptr, count, .. } => vec![*jobs_ptr, *count],
            SsaInst::Select { cond, if_true, if_false, .. }
            | SsaInst::FSelect { cond, if_true, if_false, .. } => vec![*cond, *if_true, *if_false],
            SsaInst::FMadd { a, b, c, .. } => vec![*a, *b, *c],
            SsaInst::VecFma { acc, a, b, .. } => vec![*acc, *a, *b],
            SsaInst::MemStoreU8 { ptr, idx, val }
            | SsaInst::MemStoreU16 { ptr, idx, val }
            | SsaInst::MemStoreU32 { ptr, idx, val }
            | SsaInst::MemStoreU64 { ptr, idx, val }
            | SsaInst::MemStoreF32 { ptr, idx, val }
            | SsaInst::MemStoreF64 { ptr, idx, val }
            | SsaInst::VecStore { ptr, idx, val, .. } => vec![*ptr, *idx, *val],
            SsaInst::Call { args, .. } => args.clone(),
            SsaInst::CallIndirect { fn_ptr, args, .. } => {
                let mut v = Vec::with_capacity(args.len() + 1);
                v.push(*fn_ptr);
                v.extend_from_slice(args);
                v
            }
            SsaInst::CallC { args, ret_ptr, .. } => {
                let mut v = args.clone();
                if let Some(rp) = ret_ptr {
                    v.push(*rp);
                }
                v
            }
            SsaInst::CallIndirectC { fn_ptr, args, ret_ptr, .. } => {
                let mut v = Vec::with_capacity(args.len() + 2);
                v.push(*fn_ptr);
                v.extend_from_slice(args);
                if let Some(rp) = ret_ptr {
                    v.push(*rp);
                }
                v
            }
            SsaInst::TargetOs { .. } | SsaInst::CpuFeature { .. } => Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Terminator {
    Jump {
        target: BlockId,
        args: Vec<ValId>,
    },
    Branch {
        cond: ValId,
        then_bb: BlockId,
        then_args: Vec<ValId>,
        else_bb: BlockId,
        else_args: Vec<ValId>,
    },
    Return(Option<ValId>),
}

impl Terminator {
    pub fn uses(&self) -> Vec<ValId> {
        match self {
            Terminator::Jump { args, .. } => args.clone(),
            Terminator::Branch { cond, then_args, else_args, .. } => {
                let mut v = vec![*cond];
                v.extend_from_slice(then_args);
                v.extend_from_slice(else_args);
                v
            }
            Terminator::Return(Some(v)) => vec![*v],
            Terminator::Return(None) => Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SsaBlock {
    pub id: BlockId,
    pub params: Vec<(ValId, SsaTy)>,
    pub insts: Vec<SsaInst>,
    pub term: Terminator,
    pub is_loop_header: bool,
    /// When `Some(exit_bb)`, this block is an empty structured entry wrapper for an inlined
    /// callee whose returns all jump to `exit_bb` (used by WASM32 structured CFG emission).
    pub inline_exit: Option<BlockId>,
}

#[derive(Debug, Clone)]
pub struct SsaImport {
    pub name: String,
    pub module: String,
    pub import_name: String,
    /// The library that `@link(lib = "...")` names for this function (on Windows, its DLL).
    pub link_lib: Option<String>,
    pub params: Vec<SsaTy>,
    pub ret: SsaTy,
    pub effects: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InlineHint {
    #[default]
    Default,
    /// `@inline`: always inline at call sites (compile error if recursive).
    Always,
    /// `@noinline`: never inline at call sites (ideal for outlining cold paths).
    Never,
}

pub(super) type FnDebugMeta = (
    BTreeMap<u32, String>,
    BTreeMap<u32, u32>,
    BTreeMap<u32, String>,
);

/// A natural loop detected in an SSA CFG via exact dominators.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NaturalLoop {
    pub header: usize,
    pub body: Vec<usize>,
    pub depth: u32,
}

/// Per-source-span codegen cost & hazard flags inside a loop body.
#[derive(Debug, Clone, Default)]
pub struct LoopLineCost {
    pub span_start: u32,
    pub insts: usize,
    pub bytes: usize,
    pub has_const_remat: bool,
    pub has_spill: bool,
    pub has_call: bool,
    pub has_check: bool,
}

/// Per-loop codegen cost, live register pressure, and hazard diagnostics for `flint explain --perf`.
#[derive(Debug, Clone, Default)]
pub struct LoopCodegenDiag {
    pub header_block: usize,
    pub depth: u32,
    pub block_count: usize,
    pub header_span: u32,
    pub min_span: u32,
    pub max_span: u32,
    pub insts: usize,
    pub bytes: usize,
    pub peak_gpr_pressure: usize,
    pub gpr_budget: usize,
    pub live_across: Vec<String>,
    pub spilled_vars: Vec<String>,
    pub spills_in_loop: usize,
    pub const_remat_count: usize,
    pub const_remat_vals: Vec<u64>,
    pub check_guards: usize,
    pub calls_in_loop: BTreeMap<String, usize>,
    pub span_costs: Vec<LoopLineCost>,
}

#[derive(Debug, Clone, Default)]
pub struct FnOptReport {
    pub inline_hint: InlineHint,
    pub ssa_insts: usize,
    pub inlined_callees: BTreeMap<String, usize>,
    /// Un-inlined calls remaining in this function: `callee -> (site_count, reason)`.
    pub kept_calls: BTreeMap<String, (usize, String)>,
    pub static_bounds: usize,
    pub runtime_bounds: usize,
    /// Optional `ValId.0 -> source hint` (local/param name) for spill attribution.
    pub val_hints: BTreeMap<u32, String>,
    /// Optional `ValId.0 -> source byte offset` for line-level `flint profile` heat maps.
    pub val_spans: BTreeMap<u32, u32>,
    /// Optional `SlotId.0 -> source variable name` for per-loop live/spill attribution.
    pub slot_names: BTreeMap<u32, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SsaLinkKind {
    Framework,
    Lib,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SsaLink {
    pub kind: SsaLinkKind,
    pub name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EightbyteClass {
    Integer,
    Sse,
}

/// Platform-complete C-ABI classification for a struct passed or returned by value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CStructAbi {
    /// Total C byte size (aligned to `c_align`).
    pub c_size: u32,
    /// Required C alignment in bytes (1, 2, 4, or 8).
    pub c_align: u32,
    /// AAPCS64 HFA metadata: `Some((is_f64, count))` when 1..=4 homogeneous `f32`/`f64` leaf fields.
    pub hfa: Option<(bool, u8)>,
    /// SysV AMD64 eightbyte classes (empty when `c_size > 16`, meaning `MEMORY`; else 1..=2 classes).
    pub sysv_classes: Vec<EightbyteClass>,
}

/// C-ABI argument or return value kind for `CallC`, `CallIndirectC`, and C-ABI callback functions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CAbiArg {
    /// Scalar C-ABI value with its SSA type and exact C byte width (`1`, `2`, `4`, `8`, `16`, or `0` for `Void`).
    Scalar(SsaTy, u8),
    Struct(CStructAbi),
}

/// C-ABI prologue/epilogue descriptor for a defined Flint `extern "C" fn` taking/returning structs by value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CAbiFnSig {
    pub params: Vec<CAbiArg>,
    pub ret: CAbiArg,
}

#[derive(Debug, Clone)]
pub struct SsaFn {
    pub name: String,
    pub export_name: Option<String>,
    pub params: Vec<(String, SsaTy)>,
    pub ret: SsaTy,
    pub slots: Vec<SsaTy>,
    pub inline_hint: InlineHint,
    /// Present for `extern "C" fn` definitions that pass or return structs by value.
    pub c_abi: Option<CAbiFnSig>,
    pub blocks: Vec<SsaBlock>,
    pub next_val: u32,
}

#[derive(Debug, Clone)]
pub struct HttpServerSpec {
    pub default_port: u16,
    pub cubin_path: String,
    pub entry_name: String,
    pub handler_fn: String,
}

#[derive(Debug, Clone)]
pub struct SsaProgram {
    pub imports: Vec<SsaImport>,
    pub links: Vec<SsaLink>,
    pub funcs: Vec<SsaFn>,
    pub rodata_strs: Vec<Vec<u8>>,
    pub test_names: Vec<(String, String)>, // (fn_name, display_name)
    pub http_server: Option<HttpServerSpec>,
    pub pass_log: Vec<String>,
    /// Per-function optimization & bounds diagnostics for `flint profile` and `flint explain`.
    pub fn_reports: BTreeMap<String, FnOptReport>,
}

/// Lowering ABI signature for a function.
#[derive(Debug, Clone)]
pub(super) struct LoweredSig {
    pub(super) ret: SsaTy,
    /// True if calls to this function should use C-ABI struct/scalar marshaling (`CallC`).
    pub(super) use_c_abi: bool,
    /// Present for non-`extern "C"` `@export` functions on native targets: flattened C-ABI scalar
    /// parameter list (1-to-1 with `SsaFn.params`, including hidden `out_ret` if any) so direct
    /// Flint calls emit `CallC` matching the C-ABI prologue.
    pub(super) flat_c_abis: Option<Vec<CAbiArg>>,
    /// True if this callee uses the C ABI (`extern "C"`), so narrow integer returns need sign/zero normalization.
    pub(super) is_extern_c: bool,
    /// True if this callee is exported across the C/JS/Python/WASM ABI (`@export`).
    pub(super) is_export: bool,
    /// If `Some((struct_name, field_count))`, param 0 is hidden `__sret: Ptr` (for internal fns) or C-ABI struct return.
    pub(super) sret_struct: Option<(String, usize)>,
    /// True if function returns a `SliceU8` / `Str` (hidden `__sret: Ptr` of 16 bytes: [ptr, len]).
    pub(super) sret_slice: bool,
    /// If `Some((enum_name, word_count))`, param 0 is hidden `__sret: Ptr` of `word_count * 8` bytes.
    pub(super) sret_enum: Option<(String, usize)>,
    /// True if function returns a `Buf<T>` (hidden `__sret: Ptr` of 24 bytes: [data_ptr, len, cap]).
    pub(super) sret_buf: bool,
    /// If `Some((elem_ty, len))`, param 0 is hidden `__sret: Ptr` of `ceil(len * elem_bytes / 8) * 8` bytes.
    pub(super) sret_array: Option<(Ty, usize)>,
    /// `Some(is_signed)` if function returns `i128`/`u128` (hidden `__sret: Ptr` of 16 bytes: [lo, hi]).
    pub(super) sret_i128: Option<bool>,
}

/// Representation of a Flint local/parameter in SSA lowering.
#[derive(Debug, Clone)]
pub(super) enum VarLoc {
    Scalar(SlotId, SsaTy),
    /// Scalar `inout` parameter passed by pointer (`ptr_slot: SsaTy::Ptr` -> 8/16-byte cell).
    InoutScalar(SlotId, SsaTy),
    /// 128-bit integer `(lo_slot: I64, hi_slot: I64, is_signed)`
    Int128(SlotId, SlotId, bool),
    /// 128-bit integer `inout` parameter passed by pointer (`ptr_slot: SsaTy::Ptr` -> 16-byte `[lo, hi]`).
    InoutInt128(SlotId, bool),
    /// Slice `(ptr_slot, len_slot, elem_ty)`
    Slice(SlotId, SlotId, Ty),
    /// Slice `inout` parameter passed by pointer (`ptr_slot: SsaTy::Ptr` -> 16-byte `[ptr, len]`).
    InoutSlice(SlotId, Ty),
    /// Fixed-size array view `(ptr_slot, elem_ty)`
    ArrayPtr(SlotId, Ty),
    /// Owned growable heap buffer `(hdr_slot: SsaTy::I64, elem_ty)`:
    /// `hdr` points to 24-byte stack/struct header `[0: data_ptr, 1: len, 2: cap]`.
    Buf(SlotId, Ty),
    /// Linear heap box `(ptr_slot: SsaTy::I64, inner_ty)`:
    /// `ptr` points directly to heap-allocated `inner_ty` payload.
    Box(SlotId, Ty),
    /// Linear heap box `inout` parameter passed by pointer (`ptr_slot: SsaTy::Ptr` -> 8-byte `[box_ptr]`).
    InoutBox(SlotId, Ty),
    /// Struct stored in stack/shadow-stack memory (`ptr_slot: SlotId` holds `SsaTy::Ptr`, fields at word offsets).
    StructPtr(String, SlotId),
    /// Enum stored in stack/shadow-stack memory (`ptr_slot: SlotId` holds `SsaTy::Ptr`: word 0 = tag, words 1.. = payload).
    EnumPtr(String, SlotId),
}

/// Deferred copy-out writeback emitted right after a call taking an `inout` pass-by-pointer argument.
#[derive(Debug, Clone)]
pub(super) enum InoutWriteback {
    ScalarSlot { cell_slot: SlotId, dst_slot: SlotId, ty: SsaTy },
    Int128Slot { cell_slot: SlotId, lo_slot: SlotId, hi_slot: SlotId },
    SliceSlot { cell_slot: SlotId, ptr_slot: SlotId, len_slot: SlotId },
    BoxSlot { cell_slot: SlotId, dst_slot: SlotId },
    Place { cell_slot: SlotId, place: Box<Expr>, ty: Ty },
}

/// Resolve Flint `@link(lib = "...")` directives into deduplicated Linux ELF `DT_NEEDED` names
/// (macOS `@link(framework = ...)` directives are cleanly ignored on Linux).
pub fn linux_so_names(links: &[SsaLink]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for l in links {
        if l.kind != SsaLinkKind::Lib {
            continue;
        }
        let soname = if l.name.contains(".so") || l.name.starts_with('/') {
            l.name.clone()
        } else {
            match l.name.as_str() {
                "c" | "libc" => "libc.so.6".to_string(),
                "dl" | "libdl" => "libdl.so.2".to_string(),
                "m" | "libm" => "libm.so.6".to_string(),
                "pthread" | "libpthread" => "libpthread.so.0".to_string(),
                "z" | "libz" => "libz.so.1".to_string(),
                other if other.starts_with("lib") => format!("{other}.so"),
                other => format!("lib{other}.so"),
            }
        };
        if soname != "libc.so.6" && soname != "libdl.so.2" && seen.insert(soname.clone()) {
            out.push(soname);
        }
    }
    out
}
