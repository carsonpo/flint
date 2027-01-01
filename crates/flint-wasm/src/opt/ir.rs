//! The optimizer's view of a function body: a tree of expressions.
//!
//! Operands are evaluated left to right and then the operator, as on WebAssembly's stack, so the
//! order in which a walk meets the nodes is the order in which they run. Three operators have
//! statements for operands: `Block`, `Loop` and `If` (`[condition, then-Block, else-Block?]`).

/// The type of what an expression leaves on the stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ty {
    /// Nothing.
    None,
    /// Control never gets to its end (`br`, `unreachable`, a block that ends in one of them).
    Never,
    I32,
    I64,
    F32,
    F64,
    V128,
}

impl Ty {
    pub fn is_value(self) -> bool {
        !matches!(self, Ty::None | Ty::Never)
    }

    pub fn byte(self) -> u8 {
        match self {
            Ty::None | Ty::Never => 0x40,
            Ty::I32 => 0x7F,
            Ty::I64 => 0x7E,
            Ty::F32 => 0x7D,
            Ty::F64 => 0x7C,
            Ty::V128 => 0x7B,
        }
    }

    pub fn from_byte(b: u8) -> Result<Ty, String> {
        Ok(match b {
            0x40 => Ty::None,
            0x7F => Ty::I32,
            0x7E => Ty::I64,
            0x7D => Ty::F32,
            0x7C => Ty::F64,
            0x7B => Ty::V128,
            _ => return Err(format!("wasm optimizer: unknown type {b:#x}")),
        })
    }
}

/// A branch target, unique in its function. Label 0 is the function: a branch to it returns.
pub type Label = u32;
pub const FUNCTION: Label = 0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    Nop,
    Unreachable,
    I32(i32),
    I64(i64),
    F32(u32),
    F64(u64),
    Get(u32),
    Set(u32),
    Tee(u32),
    GlobalGet(u32),
    GlobalSet(u32),
    Drop,
    Select,
    /// Any operator without an immediate (`0x45..=0xC4`), by its opcode.
    Num(u8),
    Load { op: u8, align: u8, off: u32 },
    Store { op: u8, align: u8, off: u32 },
    Simd(u32),
    SimdLane(u32, u8),
    SimdLoad { align: u8, off: u32 },
    SimdStore { align: u8, off: u32 },
    Shuffle([u8; 16]),
    MemSize,
    MemGrow,
    MemCopy,
    MemFill,
    Call(u32),
    /// Operands: the value if the target has one.
    Br(Label),
    /// Operands: the value if the target has one, then the condition.
    BrIf(Label),
    /// Statements; a branch to the label goes to the end.
    Block(Label),
    /// Statements; a branch to the label goes to the start.
    Loop(Label),
    If,
    /// A place a pass has taken the expression from, until it is put back or given up.
    Hole(u32),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub op: Op,
    pub ty: Ty,
    pub args: Vec<Expr>,
}

/// A function of the module being optimized.
#[derive(Debug, Clone)]
pub struct Func {
    pub params: Vec<Ty>,
    pub result: Ty,
    /// Every local, the parameters first.
    pub locals: Vec<Ty>,
    pub body: Expr,
    pub next_label: Label,
}

impl Func {
    pub fn new_local(&mut self, ty: Ty) -> u32 {
        self.locals.push(ty);
        self.locals.len() as u32 - 1
    }

    pub fn new_label(&mut self) -> Label {
        self.next_label += 1;
        self.next_label - 1
    }
}

/// The opcodes the passes name.
pub mod opc {
    pub const I32_EQZ: u8 = 0x45;
    pub const I32_NE: u8 = 0x47;
    pub const I32_LT_U: u8 = 0x49;
    pub const I64_EQZ: u8 = 0x50;
    pub const I64_NE: u8 = 0x52;
    pub const I64_LT_U: u8 = 0x54;
    pub const I32_ADD: u8 = 0x6A;
    pub const I32_SUB: u8 = 0x6B;
    pub const I32_MUL: u8 = 0x6C;
    pub const I32_REM_U: u8 = 0x70;
    pub const I32_AND: u8 = 0x71;
    pub const I32_OR: u8 = 0x72;
    pub const I32_XOR: u8 = 0x73;
    pub const I32_SHL: u8 = 0x74;
    pub const I32_SHR_S: u8 = 0x75;
    pub const I32_SHR_U: u8 = 0x76;
    pub const I64_ADD: u8 = 0x7C;
    pub const I64_SUB: u8 = 0x7D;
    pub const I64_MUL: u8 = 0x7E;
    pub const I64_DIV_U: u8 = 0x80;
    pub const I64_REM_U: u8 = 0x82;
    pub const I64_AND: u8 = 0x83;
    pub const I64_OR: u8 = 0x84;
    pub const I64_XOR: u8 = 0x85;
    pub const I64_SHL: u8 = 0x86;
    pub const I64_SHR_S: u8 = 0x87;
    pub const I64_SHR_U: u8 = 0x88;
    pub const WRAP: u8 = 0xA7;
    pub const EXTEND_S: u8 = 0xAC;
    pub const EXTEND_U: u8 = 0xAD;
    pub const I32_LOAD: u8 = 0x28;
    pub const I64_LOAD: u8 = 0x29;
    pub const I32_LOAD8_U: u8 = 0x2D;
    pub const I32_LOAD16_U: u8 = 0x2F;
    pub const I64_LOAD8_U: u8 = 0x31;
    pub const I64_LOAD16_U: u8 = 0x33;
    pub const I64_LOAD32_U: u8 = 0x35;
    pub const I32_STORE: u8 = 0x36;
    pub const I64_STORE: u8 = 0x37;
    pub const I32_STORE8: u8 = 0x3A;
    pub const I32_STORE16: u8 = 0x3B;
    pub const I64_STORE8: u8 = 0x3C;
    pub const I64_STORE16: u8 = 0x3D;
    pub const I64_STORE32: u8 = 0x3E;
}

/// Operand count, operand type and result type of an operator without an immediate.
pub fn num_sig(op: u8) -> Option<(usize, Ty, Ty)> {
    use Ty::{F32, F64, I32, I64};
    Some(match op {
        0x45 => (1, I32, I32),
        0x46..=0x4F => (2, I32, I32),
        0x50 => (1, I64, I32),
        0x51..=0x5A => (2, I64, I32),
        0x5B..=0x60 => (2, F32, I32),
        0x61..=0x66 => (2, F64, I32),
        0x67..=0x69 => (1, I32, I32),
        0x6A..=0x78 => (2, I32, I32),
        0x79..=0x7B => (1, I64, I64),
        0x7C..=0x8A => (2, I64, I64),
        0x8B..=0x91 => (1, F32, F32),
        0x92..=0x98 => (2, F32, F32),
        0x99..=0x9F => (1, F64, F64),
        0xA0..=0xA6 => (2, F64, F64),
        0xA7 => (1, I64, I32),
        0xA8 | 0xA9 => (1, F32, I32),
        0xAA | 0xAB => (1, F64, I32),
        0xAC | 0xAD => (1, I32, I64),
        0xAE | 0xAF => (1, F32, I64),
        0xB0 | 0xB1 => (1, F64, I64),
        0xB2 | 0xB3 => (1, I32, F32),
        0xB4 | 0xB5 => (1, I64, F32),
        0xB6 => (1, F64, F32),
        0xB7 | 0xB8 => (1, I32, F64),
        0xB9 | 0xBA => (1, I64, F64),
        0xBB => (1, F32, F64),
        0xBC => (1, F32, I32),
        0xBD => (1, F64, I64),
        0xBE => (1, I32, F32),
        0xBF => (1, I64, F64),
        0xC0 | 0xC1 => (1, I32, I32),
        0xC2..=0xC4 => (1, I64, I64),
        _ => return None,
    })
}

impl Expr {
    pub fn new(op: Op, ty: Ty, args: Vec<Expr>) -> Expr {
        Expr { op, ty, args }
    }

    pub fn nop() -> Expr {
        Expr::new(Op::Nop, Ty::None, Vec::new())
    }

    pub fn unreachable() -> Expr {
        Expr::new(Op::Unreachable, Ty::Never, Vec::new())
    }

    pub fn i32(v: i32) -> Expr {
        Expr::new(Op::I32(v), Ty::I32, Vec::new())
    }

    pub fn i64(v: i64) -> Expr {
        Expr::new(Op::I64(v), Ty::I64, Vec::new())
    }

    pub fn get(l: u32, ty: Ty) -> Expr {
        Expr::new(Op::Get(l), ty, Vec::new())
    }

    pub fn set(l: u32, v: Expr) -> Expr {
        Expr::new(Op::Set(l), Ty::None, vec![v])
    }

    /// An operator without an immediate.
    pub fn num(op: u8, args: Vec<Expr>) -> Expr {
        let ty = num_sig(op).expect("a numeric operator").2;
        Expr::new(Op::Num(op), ty, args)
    }

    pub fn br(l: Label) -> Expr {
        Expr::new(Op::Br(l), Ty::Never, Vec::new())
    }

    pub fn drop(v: Expr) -> Expr {
        Expr::new(Op::Drop, Ty::None, vec![v])
    }

    pub fn block(l: Label, ty: Ty, args: Vec<Expr>) -> Expr {
        Expr::new(Op::Block(l), ty, args)
    }

    /// Moves the expression out, and leaves a `Nop`.
    pub fn take(&mut self) -> Expr {
        std::mem::replace(self, Expr::nop())
    }

    pub fn is_const(&self) -> bool {
        matches!(self.op, Op::I32(_) | Op::I64(_) | Op::F32(_) | Op::F64(_))
    }

    pub fn is_num(&self, op: u8) -> bool {
        self.op == Op::Num(op)
    }

    /// The value of an integer constant.
    pub fn int(&self) -> Option<i64> {
        match self.op {
            Op::I32(v) => Some(i64::from(v)),
            Op::I64(v) => Some(v),
            _ => None,
        }
    }

    /// Calls `f` for this node and every node below it, operands before their operator.
    pub fn each(&self, f: &mut impl FnMut(&Expr)) {
        for a in &self.args {
            a.each(f);
        }
        f(self);
    }

    /// Like [`Expr::each`], for nodes that `f` may change.
    pub fn each_mut(&mut self, f: &mut impl FnMut(&mut Expr)) {
        for a in &mut self.args {
            a.each_mut(f);
        }
        f(self);
    }

    pub fn any(&self, f: &mut impl FnMut(&Expr) -> bool) -> bool {
        f(self) || self.args.iter().any(|a| a.any(f))
    }

    pub fn count_nodes(&self) -> usize {
        1 + self.args.iter().map(Expr::count_nodes).sum::<usize>()
    }

    /// Whether a branch goes to `l`.
    pub fn targets(&self, l: Label) -> bool {
        self.any(&mut |e| matches!(e.op, Op::Br(t) | Op::BrIf(t) if t == l))
    }
}

/// How many branches go to each label of `f`.
pub fn label_uses(f: &Func) -> Vec<u32> {
    let mut uses = vec![0u32; f.next_label as usize];
    f.body.each(&mut |e| {
        if let Op::Br(l) | Op::BrIf(l) = e.op {
            uses[l as usize] += 1;
        }
    });
    uses
}

/// How many times each local is read, and how many times it is written.
pub fn local_uses(f: &Func) -> (Vec<u32>, Vec<u32>) {
    let (mut gets, mut sets) = (vec![0u32; f.locals.len()], vec![0u32; f.locals.len()]);
    f.body.each(&mut |e| match e.op {
        Op::Get(l) => gets[l as usize] += 1,
        Op::Set(l) | Op::Tee(l) => sets[l as usize] += 1,
        _ => {}
    });
    (gets, sets)
}

/// Finds mistakes of the pass `after` in tests and debug builds: branches to labels that are not
/// open, and operands that leave no value.
pub fn check(f: &Func, after: &str) {
    fn visit(e: &Expr, open: &mut Vec<Label>, after: &str) {
        if let Op::Br(l) | Op::BrIf(l) = e.op {
            assert!(open.contains(&l), "{after}: a branch to label {l}, which is not open");
        }
        assert!(!matches!(e.op, Op::Hole(_)), "{after}: a hole");
        let label = match e.op {
            Op::Block(l) | Op::Loop(l) => Some(l),
            _ => None,
        };
        if let Some(l) = label {
            assert!(l == FUNCTION || !open.contains(&l), "{after}: label {l} twice");
            open.push(l);
        } else {
            let operands = if e.op == Op::If { 1 } else { e.args.len() };
            let ok = e.args[..operands].iter().all(|a| a.ty != Ty::None);
            assert!(ok, "{after}: an operand without a value in {e:?}");
        }
        for a in &e.args {
            visit(a, open, after);
        }
        if label.is_some() {
            open.pop();
        }
    }
    if cfg!(any(test, debug_assertions)) {
        visit(&f.body, &mut vec![FUNCTION], after);
    }
}
