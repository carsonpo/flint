//! Independently checkable proof-trace IR, exact arbitrary-precision `BigInt`,
//! proof-producing LIA refuter (`lia_unsat_traced` emitting Farkas multipliers,
//! Chvátal-Gomory GCD cuts, equality divisibility contradictions, and finite
//! integer splits), and zero-dependency compact JSON serializer.
//!
//! Every emitted trace is self-contained and verified from scratch by the tiny
//! standalone zero-dependency `flint-check-proof` binary (which imports nothing
//! from `flint-proof` or `flint-check`).

mod json;
mod json_axiom;
mod lia;
mod share;

pub(crate) use crate::bigint::BigInt;
pub(crate) use lia::{lia_unsat_traced, lia_unsat_traced_dense, lia_unsat_traced_refs};

use crate::bv::BvRupCert;
use crate::logic::{Formula, Term};
use std::collections::BTreeMap;

pub const TRACE_FORMAT_VERSION: &str = "flint-proof-trace-v2";

// ============================================================================
// 2. Self-Contained Proof Trace IR
// ============================================================================

#[derive(Debug, Clone)]
pub struct TraceBundle {
    pub format_version: String,
    pub kernel_version: String,
    pub compiler_fingerprint: String,
    pub source_file: String,
    pub source_sha256: String,
    pub vcs: Vec<VcTrace>,
}

#[derive(Debug, Clone)]
pub struct VcTrace {
    pub item_kind: String,
    pub item_name: String,
    pub obligation: String,
    pub arr_bounds: BTreeMap<String, (BigInt, BigInt)>,
    pub hyps: Vec<Formula>,
    pub goal: Formula,
    pub proof: GoalProof,
}

#[derive(Debug, Clone)]
pub enum GoalProof {
    TrueLeaf,
    Assumed,
    SplitAnd(Vec<GoalProof>),
    IntroImp(Box<GoalProof>),
    IntroForall { sk: String, sub: Box<GoalProof> },
    IntroExists { witness: Term, sub: Box<GoalProof> },
    Refute(Box<RefuteNode>),
}

#[derive(Debug, Clone)]
pub enum RefuteNode {
    FalseLeaf,
    LiaLeaf {
        axioms: Vec<TheoryAxiom>,
        lia: LiaProof,
    },
    NeRefute {
        axioms: Vec<TheoryAxiom>,
        x: Term,
        y: Term,
        lt_proof: LiaProof,
        gt_proof: LiaProof,
    },
    Skolem {
        forall_formula: Formula,
        sk: String,
        sub: Box<RefuteNode>,
    },
    ExistsElim {
        exists_formula: Formula,
        sk: String,
        sub: Box<RefuteNode>,
    },
    ForallInst {
        axioms: Vec<TheoryAxiom>,
        forall_formula: Formula,
        witness: Term,
        lo_proof: LiaProof,
        hi_proof: LiaProof,
        sub: Box<RefuteNode>,
    },
    CaseOr {
        axioms: Vec<TheoryAxiom>,
        or_formula: Formula,
        branches: Vec<RefuteNode>,
    },
    CaseNe {
        x: Term,
        y: Term,
        lt: Box<RefuteNode>,
        gt: Box<RefuteNode>,
    },
    CaseCut {
        cond: Formula,
        pos: Box<RefuteNode>,
        neg: Box<RefuteNode>,
    },
    CaseIte {
        ite_term: Term,
        cond: Formula,
        then_term: Term,
        else_term: Term,
        then_sub: Box<RefuteNode>,
        else_sub: Box<RefuteNode>,
    },
    BvRup {
        axioms: Vec<TheoryAxiom>,
        cert: BvRupCert,
    },
}

#[derive(Debug, Clone)]
pub enum LiaProof {
    /// Flat Farkas certificate: `Σ coeff * lin_facts[idx]` cancels all atoms to `0 + c <= 0` (`c > 0`)
    /// or `0 + c == 0` (`c != 0` when all used facts are equalities). Every inequality coeff is `>= 0`.
    Farkas {
        terms: Vec<(usize, String)>,
    },
    /// Equality GCD divisibility contradiction: `Σ coeff * eq_facts[idx]` has all variable coeffs
    /// divisible by `g > 1`, while constant term is NOT divisible by `g`.
    EqGcd {
        terms: Vec<(usize, String)>,
        g: String,
    },
    /// Chvátal-Gomory / Omega GCD cut step: combines `terms` into `S`, verifies `g > 1` divides all
    /// variable coeffs of `S`, appends `S / g` (ceiling on constant if inequality, exact if equality)
    /// to `lin_facts`, and continues with `sub`.
    CutStep {
        terms: Vec<(usize, String)>,
        g: String,
        is_eq: bool,
        sub: Box<LiaProof>,
    },
    /// Finite integer case split: proves `lo <= var <= hi` via `lo_proof` / `hi_proof`, then refutes
    /// each `var == v` for `v in lo..=hi`.
    IntSplit {
        var: Term,
        lo: String,
        hi: String,
        lo_proof: Box<LiaProof>,
        hi_proof: Box<LiaProof>,
        cases: Vec<LiaProof>,
    },
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum TheoryAxiom {
    NeTighten {
        x: Term,
        y: Term,
        /// `true` => derive `x + 1 <= y` from `x <= y && x != y`; `false` => derive `y + 1 <= x` from `y <= x && x != y`
        x_le_y: bool,
        le_proof: LiaProof,
    },
    LenNonNeg { arr: String },
    ArrBounds { arr: String, idx: Term },
    LoadU64Bounds { name: String, args: Vec<Term> },
    DivModConst { num: Term, denom: BigInt, n_nn: LiaProof },
    DivConstExact { num: Term, denom: BigInt, k: BigInt, eq_lo: LiaProof, eq_hi: LiaProof },
    ModConstPeriod { num: Term, denom: BigInt, k: BigInt, base_nn: LiaProof, base_lt: LiaProof },
    DivVarBounds { num: Term, denom: Term, d_pos: LiaProof, n_nn: LiaProof },
    DivModVar { num: Term, denom: Term, d_pos: LiaProof, n_nn: LiaProof },
    DivVarConst { num: Term, denom: Term, k: BigInt, eq_lo: LiaProof, eq_hi: LiaProof, n_nn: LiaProof },
    ModVarBounds { num: Term, denom: Term, d_pos: LiaProof, n_nn: LiaProof },
    ModVarConst { num: Term, denom: Term, k: BigInt, eq_lo: LiaProof, eq_hi: LiaProof, n_nn: LiaProof },
    ModVarAlign { a: Term, d: Term, a_nn: LiaProof, d_pos: LiaProof },
    ModVarMult { k: Term, d: Term, swapped: bool, k_nn: LiaProof, d_pos: LiaProof },
    ModVarSpacing {
        n1: Term,
        n2: Term,
        d: Term,
        d_pos: LiaProof,
        r1_lo: LiaProof,
        r1_hi: LiaProof,
        r2_lo: LiaProof,
        r2_hi: LiaProof,
        lt_pf: LiaProof,
    },
    MulNonNeg { a: Term, b: Term, a_nn: LiaProof, b_nn: LiaProof },
    MulConst { a: Term, b: Term, k: BigInt, on_lhs: bool, eq_lo: LiaProof, eq_hi: LiaProof },
    MulDivLe {
        a: Term,
        b: Term,
        num: Term,
        is_const_div: bool,
        swapped: bool,
        b_pos: LiaProof,
        a_nn: LiaProof,
        num_nn: LiaProof,
        le_q: LiaProof,
    },
    MulDivConverse {
        a: Term,
        b: Term,
        num: Term,
        is_const_div: bool,
        swapped: bool,
        b_pos: LiaProof,
        a_nn: LiaProof,
        num_nn: LiaProof,
        le_num: LiaProof,
    },
    MulUb {
        a: Term,
        b: Term,
        ua: BigInt,
        ub: BigInt,
        a_nn: LiaProof,
        b_nn: LiaProof,
        a_le: LiaProof,
        b_le: LiaProof,
    },
    MulDistConst { a: Term, b: Term, c: BigInt },
    /// Checked commutative-ring polynomial identity: `lhs == rhs` verified by exact `BigInt`
    /// multivariate monomial expansion (`canon_poly(lhs) == canon_poly(rhs)`).
    PolyEq { lhs: Term, rhs: Term },
    /// Checked exact-multiple division/modulo witness (valid for all integers `num, quot` and
    /// `denom >= 1`, including negative dividends under truncating-toward-zero semantics):
    /// proves `1 <= denom` and `num == quot * denom`, yielding `num / denom == quot` and `num % denom == 0`.
    DivModExact {
        num: Term,
        denom: Term,
        quot: Term,
        d_pos: LiaProof,
        eq_lo: LiaProof,
        eq_hi: LiaProof,
    },
    /// Checked signed/unsigned interval multiplication bounds:
    /// proves `la <= a <= ua` and `lb <= b <= ub`, yielding `min(corners) <= a * b <= max(corners)`.
    MulBounds {
        a: Term,
        b: Term,
        la: BigInt,
        ua: BigInt,
        lb: BigInt,
        ub: BigInt,
        a_ge: LiaProof,
        a_le: LiaProof,
        b_ge: LiaProof,
        b_le: LiaProof,
    },
    MulMono {
        a1: Term,
        a2: Term,
        b: Term,
        strict: bool,
        a_cmp: LiaProof,
        b_nn: LiaProof,
    },
    IteBounds { ite_term: Term, cond: Formula, lo: BigInt, hi: BigInt },
    IteEval { ite_term: Term, cond: Formula, then_term: Term, else_term: Term, is_then: bool, cond_proof: Box<RefuteNode> },
    RangeCountBounds { arr: String, needle: Term, lo: Term, hi: Term, le_pf: Option<LiaProof> },
    RangeCountEmpty { arr: String, needle: Term, lo: Term, hi: Term, le_pf: LiaProof },
    RangeCountUnfold {
        arr: String,
        needle: Term,
        lo: Term,
        hi1: Term,
        k: i128,
        lo_le_hi1: LiaProof,
    },
    RangeCountAdd {
        arr: String,
        needle: Term,
        lo1: Term,
        hi1: Term,
        lo2: Term,
        hi2: Term,
        lo3: Term,
        hi3: Term,
        mid_eq: (LiaProof, LiaProof),
        lo_eq: (LiaProof, LiaProof),
        hi_eq: (LiaProof, LiaProof),
        le1: LiaProof,
        le2: LiaProof,
    },
    RangeProdNonNeg { arr: String, lo: Term, hi: Term },
    RangeProdEmpty { arr: String, lo: Term, hi: Term, le_pf: LiaProof },
    RangeProdUnfold {
        arr: String,
        lo1: Term,
        hi1: Term,
        lo2: Term,
        lo_eq: (LiaProof, LiaProof),
        lo_le_hi1: LiaProof,
    },
    Congruence {
        t1: Term,
        t2: Term,
        arg_eqs: Vec<(LiaProof, LiaProof)>,
    },
    BitAndRange { a: Term, b: Term, a_nn: LiaProof, b_nn: LiaProof },
    BitOrRange { a: Term, b: Term, a_nn: LiaProof, b_nn: LiaProof },
    BitXorRange { a: Term, b: Term, a_nn: LiaProof, b_nn: LiaProof },
    BitPow2Ub {
        is_xor: bool,
        a: Term,
        b: Term,
        k: u32,
        a_nn: LiaProof,
        b_nn: LiaProof,
        a_lt: LiaProof,
        b_lt: LiaProof,
    },
    BitAddIdentity { a: Term, b: Term, a_nn: LiaProof, b_nn: LiaProof },
    BitDisjoint {
        a: Term,
        b: Term,
        q: Term,
        k: u32,
        a_nn: LiaProof,
        a_lt: LiaProof,
        q_nn: LiaProof,
        b_eq: (LiaProof, LiaProof),
    },
    BitEqId { op: u8, a: Term, b: Term, eq_p: (LiaProof, LiaProof) },
    BitZeroId { op: u8, a: Term, b: Term, on_lhs: bool, eq_p: (LiaProof, LiaProof) },
    ShrRange { a: Term, s: Term, a_nn: LiaProof, s_nn: LiaProof },
    ShrBound { a: Term, s: Term, k: u32, a_nn: LiaProof, s_ge_k: LiaProof },
    ShrConst { a: Term, s: Term, k: u32, a_nn: LiaProof, s_eq: (LiaProof, LiaProof) },
    ShlRange { a: Term, s: Term, a_nn: LiaProof, s_nn: LiaProof },
    ShlBound {
        a: Term,
        s: Term,
        k: u32,
        is_ub: bool,
        a_nn: LiaProof,
        s_nn: LiaProof,
        s_cmp: LiaProof,
    },
    ShlConst { a: Term, s: Term, k: u32, a_nn: LiaProof, s_eq: (LiaProof, LiaProof) },
    ShlShrRoundtrip { x: Term, s: Term, x_nn: LiaProof, s_nn: LiaProof },
    ShrDivPow2 { x: Term, s: Term, x_nn: LiaProof, s_nn: LiaProof },
    ShlMulPow2 { x: Term, s: Term, x_nn: LiaProof, s_nn: LiaProof },
}
