//! What an expression reads, writes and can do, for deciding whether two may change places.
//!
//! A load counts as a read of memory and not as a trap. The SSA passes already treat a load whose
//! value is not used as nothing, so that an address outside memory is no defined way to stop.

use super::ir::*;

pub const MEM_R: u8 = 1;
pub const MEM_W: u8 = 2;
pub const GLOBAL_R: u8 = 4;
pub const GLOBAL_W: u8 = 8;
/// May stop the program (`unreachable`, a division, a conversion that is out of range).
pub const TRAP: u8 = 16;
/// May go elsewhere (`br` to a place outside the expression).
pub const BRANCH: u8 = 32;
/// May not come back (a loop).
pub const LOOP: u8 = 64;

/// What must stay: the expression does more than compute a value.
pub const SIDE: u8 = MEM_W | GLOBAL_W | TRAP | BRANCH | LOOP;

/// The effects of an expression.
#[derive(Debug, Clone, Default)]
pub struct Effects {
    pub flags: u8,
    /// The locals it reads and writes.
    pub reads: Vec<u32>,
    pub writes: Vec<u32>,
}

/// What `e` itself does, without its operands and apart from locals.
pub fn flags_of_node(e: &Expr) -> u8 {
    match e.op {
        Op::Load { .. } | Op::SimdLoad { .. } | Op::MemSize => MEM_R,
        Op::Store { .. } | Op::SimdStore { .. } | Op::MemFill | Op::MemCopy => MEM_R | MEM_W,
        Op::GlobalGet(_) => GLOBAL_R,
        Op::GlobalSet(_) => GLOBAL_W,
        Op::Call(_) | Op::MemGrow => MEM_R | MEM_W | GLOBAL_R | GLOBAL_W | TRAP | LOOP,
        Op::Unreachable => TRAP,
        Op::Num(op) if num_traps(op, &e.args) => TRAP,
        Op::Br(_) | Op::BrIf(_) => BRANCH,
        Op::Loop(_) => LOOP,
        Op::Hole(_) => MEM_R | MEM_W | GLOBAL_R | GLOBAL_W | TRAP | BRANCH | LOOP,
        _ => 0,
    }
}

fn num_traps(op: u8, args: &[Expr]) -> bool {
    match op {
        // div_s, div_u, rem_s, rem_u: fine by a constant other than 0 and -1
        0x6D..=0x70 | 0x7F..=0x82 => !matches!(args[1].int(), Some(c) if c != 0 && c != -1),
        // truncations of floats
        0xA8..=0xAB | 0xAE..=0xB1 => true,
        _ => false,
    }
}

impl Effects {
    pub fn of(e: &Expr) -> Effects {
        let mut fx = Effects::default();
        let (mut inside, mut targets) = (Vec::new(), Vec::new());
        e.each(&mut |n| {
            match n.op {
                Op::Get(l) => fx.reads.push(l),
                Op::Set(l) | Op::Tee(l) => fx.writes.push(l),
                Op::Block(l) | Op::Loop(l) => inside.push(l),
                Op::Br(l) | Op::BrIf(l) => return targets.push(l),
                _ => {}
            }
            fx.flags |= flags_of_node(n);
        });
        if targets.iter().any(|l| !inside.contains(l)) {
            fx.flags |= BRANCH;
        }
        fx
    }

    /// Whether this may not change places with a write of `local`.
    pub fn sees_write(&self, local: u32) -> bool {
        self.flags & BRANCH != 0 || self.reads.contains(&local) || self.writes.contains(&local)
    }

    /// Nothing is missed when it is not computed.
    pub fn is_pure(&self) -> bool {
        self.flags & SIDE == 0 && self.writes.is_empty()
    }

    /// Whether this may not change places with something that does `flags` (locals apart). Two
    /// traps may not either: which one stops the program can be seen from outside.
    pub fn conflicts(&self, flags: u8) -> bool {
        let clash = |a: u8, b: u8| {
            (a & MEM_W != 0 && b & (MEM_R | MEM_W | TRAP) != 0)
                || (a & GLOBAL_W != 0 && b & (GLOBAL_R | GLOBAL_W | TRAP) != 0)
                || (a & (LOOP | BRANCH | TRAP) != 0 && b & SIDE != 0)
        };
        clash(self.flags, flags) || clash(flags, self.flags)
    }

    /// Whether this may not change places with `other`.
    pub fn conflicts_with(&self, other: &Effects) -> bool {
        let meets = |a: &[u32], b: &[u32]| a.iter().any(|l| b.contains(l));
        self.conflicts(other.flags)
            || (self.flags & BRANCH != 0 && !other.writes.is_empty())
            || (other.flags & BRANCH != 0 && !self.writes.is_empty())
            || meets(&self.writes, &other.reads)
            || meets(&self.writes, &other.writes)
            || meets(&self.reads, &other.writes)
    }
}

/// What is left of `e` when its value is not wanted: the statements with an effect, in order.
pub fn discard(e: Expr, out: &mut Vec<Expr>) {
    if !e.ty.is_value() {
        if e.op != Op::Nop {
            out.push(e);
        }
        return;
    }
    match e.op {
        Op::Tee(l) => out.push(Expr::new(Op::Set(l), Ty::None, e.args)),
        // (A branch to the end of an arm brings a value, too.)
        Op::If if e.args[1..].iter().any(|a| matches!(a.op, Op::Block(l) if a.targets(l))) => {
            out.push(Expr::drop(e));
        }
        Op::If => {
            let mut args = e.args;
            for arm in &mut args[1..] {
                discard_last(arm);
            }
            out.push(Expr::new(Op::If, Ty::None, args));
        }
        Op::Block(l) if !e.targets(l) => {
            let mut e = e;
            discard_last(&mut e);
            out.append(&mut e.args);
        }
        Op::Block(_) | Op::Loop(_) => out.push(Expr::drop(e)),
        _ if flags_of_node(&e) & SIDE != 0 => out.push(Expr::drop(e)),
        _ => {
            for a in e.args {
                discard(a, out);
            }
        }
    }
}

fn discard_last(block: &mut Expr) {
    if let Some(last) = block.args.pop() {
        discard(last, &mut block.args);
    }
    if block.ty.is_value() {
        block.ty = Ty::None;
    }
}
