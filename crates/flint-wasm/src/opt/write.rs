//! From a tree to the bytes of a function body.

use super::ir::*;
use crate::enc::{put_sleb32, put_sleb64, put_uleb};

struct Writer {
    out: Vec<u8>,
    /// The label of each open frame.
    frames: Vec<Label>,
    /// Branches to each label.
    uses: Vec<u32>,
}

/// The body of `f`: its local declarations and its code.
pub fn write_body(f: &Func) -> Vec<u8> {
    let mut groups: Vec<(u32, Ty)> = Vec::new();
    for &ty in &f.locals[f.params.len()..] {
        match groups.last_mut() {
            Some(g) if g.1 == ty => g.0 += 1,
            _ => groups.push((1, ty)),
        }
    }
    let mut w = Writer { out: Vec::new(), frames: vec![FUNCTION], uses: label_uses(f) };
    put_uleb(&mut w.out, groups.len() as u32);
    for (n, ty) in groups {
        put_uleb(&mut w.out, n);
        w.out.push(ty.byte());
    }
    w.statements(&f.body.args, f.result);
    w.out.push(0x0B);
    w.out
}

impl Writer {
    /// Writes statements of which the last leaves a `want`.
    fn statements(&mut self, list: &[Expr], want: Ty) {
        for (i, e) in list.iter().enumerate() {
            self.expr(e, if i + 1 == list.len() { want } else { Ty::None });
        }
    }

    /// An arm of an `if`: a branch to its label goes to the end of the `if`.
    fn arm(&mut self, arm: &Expr, want: Ty) {
        let Op::Block(l) = arm.op else { unreachable!("an arm is a block") };
        self.frames.push(l);
        self.statements(&arm.args, want);
        self.frames.pop();
    }

    fn branch(&mut self, l: Label, conditional: bool) {
        if l == FUNCTION && !conditional {
            self.out.push(0x0F);
            return;
        }
        let depth = self.frames.iter().rev().position(|&f| f == l).expect("an open label");
        self.out.push(if conditional { 0x0D } else { 0x0C });
        put_uleb(&mut self.out, depth as u32);
    }

    /// Writes `e`. Where it stands a `want` is expected: a block that never gets to its end is
    /// given that type, and the code after it needs no `unreachable`.
    fn expr(&mut self, e: &Expr, want: Ty) {
        let ty = if e.ty == Ty::Never { want } else { e.ty };
        match e.op {
            Op::Block(l) if self.uses[l as usize] == 0 => return self.statements(&e.args, ty),
            Op::Block(l) | Op::Loop(l) => {
                self.out.push(if matches!(e.op, Op::Loop(_)) { 0x03 } else { 0x02 });
                self.out.push(ty.byte());
                self.frames.push(l);
                self.statements(&e.args, ty);
                self.frames.pop();
                self.out.push(0x0B);
                return;
            }
            Op::If => {
                self.expr(&e.args[0], Ty::I32);
                self.out.push(0x04);
                self.out.push(ty.byte());
                self.arm(&e.args[1], ty);
                if let Some(other) = e.args.get(2) {
                    self.out.push(0x05);
                    self.arm(other, ty);
                }
                self.out.push(0x0B);
                return;
            }
            _ => {}
        }
        if let Some((op, x, minus)) = shorter_sum(e) {
            self.expr(x, x.ty);
            write_op(&mut self.out, &minus);
            self.out.push(op);
            return;
        }
        for a in &e.args {
            self.expr(a, a.ty);
        }
        if let Op::Br(l) | Op::BrIf(l) = e.op {
            return self.branch(l, matches!(e.op, Op::BrIf(_)));
        }
        write_op(&mut self.out, &e.op);
    }
}

/// `x + 64` takes a byte more than `x - -64`, as 2^(7n - 1) has one more sign bit than its opposite.
fn shorter_sum(e: &Expr) -> Option<(u8, &Expr, Op)> {
    let Op::Num(op @ (opc::I32_ADD | opc::I64_ADD)) = e.op else { return None };
    let c = e.args[1].int()?;
    if c <= 0 || c.count_ones() != 1 || c.trailing_zeros() % 7 != 6 {
        return None;
    }
    let minus = if op == opc::I32_ADD { Op::I32((c as i32).wrapping_neg()) } else { Op::I64(-c) };
    Some((op + 1, &e.args[0], minus))
}

fn write_op(out: &mut Vec<u8>, op: &Op) {
    let with = |out: &mut Vec<u8>, op: u8, n: u32| {
        out.push(op);
        put_uleb(out, n);
    };
    match *op {
        Op::Nop => {}
        Op::Unreachable => out.push(0x00),
        Op::I32(v) => {
            out.push(0x41);
            put_sleb32(out, v);
        }
        Op::I64(v) => {
            out.push(0x42);
            put_sleb64(out, v);
        }
        Op::F32(b) => {
            out.push(0x43);
            out.extend_from_slice(&b.to_le_bytes());
        }
        Op::F64(b) => {
            out.push(0x44);
            out.extend_from_slice(&b.to_le_bytes());
        }
        Op::Get(l) => with(out, 0x20, l),
        Op::Set(l) => with(out, 0x21, l),
        Op::Tee(l) => with(out, 0x22, l),
        Op::GlobalGet(g) => with(out, 0x23, g),
        Op::GlobalSet(g) => with(out, 0x24, g),
        Op::Drop => out.push(0x1A),
        Op::Select => out.push(0x1B),
        Op::Num(op) => out.push(op),
        Op::Load { op, align, off } | Op::Store { op, align, off } => {
            out.extend_from_slice(&[op, align]);
            put_uleb(out, off);
        }
        Op::Simd(op) => with(out, 0xFD, op),
        Op::SimdLane(op, lane) => {
            with(out, 0xFD, op);
            out.push(lane);
        }
        Op::SimdLoad { align, off } => {
            out.extend_from_slice(&[0xFD, 0x00, align]);
            put_uleb(out, off);
        }
        Op::SimdStore { align, off } => {
            out.extend_from_slice(&[0xFD, 0x0B, align]);
            put_uleb(out, off);
        }
        Op::Shuffle(lanes) => {
            out.extend_from_slice(&[0xFD, 0x0D]);
            out.extend_from_slice(&lanes);
        }
        Op::MemSize => out.extend_from_slice(&[0x3F, 0x00]),
        Op::MemGrow => out.extend_from_slice(&[0x40, 0x00]),
        Op::MemCopy => out.extend_from_slice(&[0xFC, 0x0A, 0x00, 0x00]),
        Op::MemFill => out.extend_from_slice(&[0xFC, 0x0B, 0x00]),
        Op::Call(f) => with(out, 0x10, f),
        Op::Br(_) | Op::BrIf(_) | Op::Block(_) | Op::Loop(_) | Op::If | Op::Hole(_) => {
            unreachable!("written by its caller")
        }
    }
}

/// How many bytes `e` takes (a local index counted as one byte).
pub fn size_of(e: &Expr) -> usize {
    let own = match e.op {
        Op::Block(_) | Op::Loop(_) => 3,
        Op::If => 3 + usize::from(e.args.len() > 2),
        Op::Br(FUNCTION) => 1,
        Op::Br(_) | Op::BrIf(_) | Op::Get(_) | Op::Set(_) | Op::Tee(_) | Op::Call(_) => 2,
        Op::Num(_) | Op::Drop | Op::Select | Op::Unreachable => 1,
        Op::Nop | Op::Hole(_) => 0,
        ref op => {
            let mut out = Vec::with_capacity(20);
            write_op(&mut out, op);
            out.len()
        }
    };
    // (The arms of an `if` are not blocks of their own.)
    let arms = if e.op == Op::If { 3 * (e.args.len() - 1) } else { 0 };
    own + e.args.iter().map(size_of).sum::<usize>() - arms
}
