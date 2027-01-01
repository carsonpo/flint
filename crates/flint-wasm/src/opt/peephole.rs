//! Rewrites an operator and its operands to something shorter that computes the same.

use super::bits::{Bits, Known, is_bool, width};
use super::effects::Effects;
use super::ir::*;
use super::write::size_of;

/// Nothing of a program lies below this address (`enc::DATA_BASE`).
const LOWEST_ADDRESS: i64 = 1024;

pub struct Peephole<'a> {
    pub bits: Bits,
    pub known: &'a Known,
}

/// Rewrites every expression of `f`.
pub fn peephole(f: &mut Func, index: usize, known: &Known) {
    let p = Peephole { bits: Bits::of(f, Some(index), known), known };
    f.body.each_mut(&mut |e| p.rewrite(e));
}

/// The comparison that is true when `op` is false. (Not for the order of floats: NaN.)
fn opposite(op: u8) -> Option<u8> {
    Some(match op {
        0x46 | 0x51 | 0x5B | 0x61 => op + 1,
        0x47 | 0x52 | 0x5C | 0x62 => op - 1,
        // lt_s, lt_u | ge_s, ge_u
        0x48 | 0x49 | 0x53 | 0x54 => op + 6,
        0x4E | 0x4F | 0x59 | 0x5A => op - 6,
        // gt_s, gt_u | le_s, le_u
        0x4A | 0x4B | 0x55 | 0x56 => op + 2,
        0x4C | 0x4D | 0x57 | 0x58 => op - 2,
        _ => return None,
    })
}

fn inverts_free(c: &Expr) -> bool {
    match c.op {
        Op::Num(opc::I32_EQZ) => true,
        Op::Num(opc::I32_AND | opc::I32_OR) => {
            // (As an operand and not as a condition each has to stay 0 or 1.)
            c.args.iter().all(|a| {
                is_bool(a) && inverts_free(a) && (!a.is_num(opc::I32_EQZ) || is_bool(&a.args[0]))
            })
        }
        Op::Num(op) => opposite(op).is_some(),
        _ => false,
    }
}

/// Turns the condition `c` into its opposite; if that would take one more instruction, only if
/// `force`. Says whether it did.
pub fn invert(c: &mut Expr, force: bool) -> bool {
    if !inverts_free(c) {
        if force {
            *c = Expr::num(opc::I32_EQZ, vec![c.take()]);
        }
        return force;
    }
    match c.op {
        Op::Num(opc::I32_EQZ) => *c = c.args.pop().unwrap(),
        Op::Num(op @ (opc::I32_AND | opc::I32_OR)) => {
            c.op = Op::Num(if op == opc::I32_AND { opc::I32_OR } else { opc::I32_AND });
            for a in &mut c.args {
                invert(a, false);
            }
        }
        Op::Num(op) => c.op = Op::Num(opposite(op).unwrap()),
        _ => unreachable!("it inverts for free"),
    }
    true
}

fn fold(op: u8, a: i64, b: i64) -> Option<Expr> {
    let (x, y) = (a as i32, b as i32);
    Some(match op {
        opc::I32_ADD => Expr::i32(x.wrapping_add(y)),
        opc::I32_SUB => Expr::i32(x.wrapping_sub(y)),
        opc::I32_MUL => Expr::i32(x.wrapping_mul(y)),
        opc::I32_AND => Expr::i32(x & y),
        opc::I32_OR => Expr::i32(x | y),
        opc::I32_XOR => Expr::i32(x ^ y),
        opc::I32_SHL => Expr::i32(x.wrapping_shl(y as u32)),
        opc::I32_SHR_U => Expr::i32((x as u32).wrapping_shr(y as u32) as i32),
        opc::I32_SHR_S => Expr::i32(x.wrapping_shr(y as u32)),
        0x46..=0x4F => {
            let (u, v) = (x as u32, y as u32);
            let r = [x == y, x != y, x < y, u < v, x > y, u > v, x <= y, u <= v, x >= y, u >= v];
            Expr::i32(i32::from(r[op as usize - 0x46]))
        }
        0x51..=0x5A => {
            let (u, v) = (a as u64, b as u64);
            let r = [a == b, a != b, a < b, u < v, a > b, u > v, a <= b, u <= v, a >= b, u >= v];
            Expr::i32(i32::from(r[op as usize - 0x51]))
        }
        opc::I64_ADD => Expr::i64(a.wrapping_add(b)),
        opc::I64_SUB => Expr::i64(a.wrapping_sub(b)),
        opc::I64_MUL => Expr::i64(a.wrapping_mul(b)),
        opc::I64_AND => Expr::i64(a & b),
        opc::I64_OR => Expr::i64(a | b),
        opc::I64_XOR => Expr::i64(a ^ b),
        opc::I64_SHL => Expr::i64(a.wrapping_shl(b as u32)),
        opc::I64_SHR_U => Expr::i64((a as u64).wrapping_shr(b as u32) as i64),
        opc::I64_SHR_S => Expr::i64(a.wrapping_shr(b as u32)),
        _ => return None,
    })
}

/// The 32-bit operator that computes the low half of what the 64-bit one does, from low halves.
fn low_half(op: u8) -> Option<u8> {
    Some(match op {
        opc::I64_ADD => opc::I32_ADD,
        opc::I64_SUB => opc::I32_SUB,
        opc::I64_MUL => opc::I32_MUL,
        opc::I64_AND => opc::I32_AND,
        opc::I64_OR => opc::I32_OR,
        opc::I64_XOR => opc::I32_XOR,
        _ => return None,
    })
}

fn constant(w: u8, v: i64) -> Expr {
    if w == 32 { Expr::i32(v as i32) } else { Expr::i64(v) }
}

/// Short enough, and harmless enough, to be computed whether or not it is wanted.
fn is_cheap(e: &Expr, nodes: usize) -> bool {
    e.count_nodes() <= nodes
        && !e.any(&mut |n| {
            matches!(
                n.op,
                Op::Load { .. } | Op::SimdLoad { .. } | Op::If | Op::Block(_) | Op::Loop(_)
            ) || matches!(n.op, Op::Num(0x6D..=0x70 | 0x7F..=0x82))
        })
        && Effects::of(e).is_pure()
}

impl Peephole<'_> {
    fn b(&self, e: &Expr) -> u8 {
        self.bits.bits(e, self.known)
    }

    /// Rewrites `e` until nothing applies; its operands are done.
    pub fn rewrite(&self, e: &mut Expr) {
        for _ in 0..16 {
            if !self.step(e) {
                return;
            }
        }
    }

    fn step(&self, e: &mut Expr) -> bool {
        match e.op {
            Op::Num(op) => self.num(op, e),
            Op::Select => self.select(e),
            Op::If => self.if_(e),
            Op::BrIf(l) => match e.args[0].int() {
                Some(0) => {
                    *e = Expr::nop();
                    true
                }
                Some(_) => {
                    *e = Expr::br(l);
                    true
                }
                None => self.condition(&mut e.args[0]),
            },
            Op::Load { off, .. } | Op::SimdLoad { off, .. } => {
                let n = self.address(&mut e.args[0], off);
                self.add_offset(e, n)
            }
            Op::Store { op, align, off } => {
                let n = self.address(&mut e.args[0], off);
                self.add_offset(e, n) | self.stored(op, align, e)
            }
            Op::SimdStore { off, .. } => {
                let n = self.address(&mut e.args[0], off);
                self.add_offset(e, n)
            }
            _ => false,
        }
    }

    fn add_offset(&self, e: &mut Expr, n: u32) -> bool {
        if let Op::Load { off, .. }
        | Op::Store { off, .. }
        | Op::SimdLoad { off, .. }
        | Op::SimdStore { off, .. } = &mut e.op
        {
            *off += n;
        }
        n != 0
    }

    /// Takes the constant part out of an address, for the offset of the load or store.
    ///
    /// An offset is added without wrapping around, the operators wrap at 2^32. Both give the same
    /// for an address `rest + n` of anything in memory: `n` is less than `LOWEST_ADDRESS`, so
    /// that `rest` cannot be negative; or `rest` and `n` are both known to be less than 2^31.
    fn address(&self, a: &mut Expr, off: u32) -> u32 {
        if a.is_const() {
            return 0;
        }
        let Some(n) = addend(a) else { return 0 };
        let n = i64::from(n as i32);
        let all = n + i64::from(off);
        if n <= 0 || all >= 1 << 31 {
            return 0;
        }
        let mut rest = a.clone();
        remove_addend(&mut rest);
        rest.each_mut(&mut |e| self.rewrite(e));
        if all >= LOWEST_ADDRESS && self.b(&rest) > 31 {
            return 0;
        }
        *a = rest;
        n as u32
    }

    /// The value of a store that keeps only its low bits.
    fn stored(&self, op: u8, align: u8, e: &mut Expr) -> bool {
        let (kept, narrow) = match op {
            opc::I64_STORE8 => (8, opc::I32_STORE8),
            opc::I64_STORE16 => (16, opc::I32_STORE16),
            opc::I64_STORE32 => (32, opc::I32_STORE),
            opc::I32_STORE8 => (8, op),
            opc::I32_STORE16 => (16, op),
            _ => return false,
        };
        let v = &mut e.args[1];
        if let Op::Num(opc::I32_AND | opc::I64_AND) = v.op {
            if let Some(mask) = v.args[1].int() {
                let low = (1i64 << kept) - 1;
                if mask & low == low {
                    *v = v.args.swap_remove(0);
                    return true;
                }
            }
        }
        if narrow != op && narrowing_cost(v, self) < 0 {
            let v = narrowed(v.take(), self);
            e.args[1] = v;
            let Op::Store { off, .. } = e.op else { unreachable!() };
            e.op = Op::Store { op: narrow, align, off };
            return true;
        }
        false
    }

    /// An expression of which only matters whether it is 0.
    fn condition(&self, c: &mut Expr) -> bool {
        match c.op {
            Op::Num(opc::I32_NE) if c.args[1].int() == Some(0) => {
                *c = c.args.swap_remove(0);
                true
            }
            Op::Num(opc::I32_EQZ) if c.args[0].is_num(opc::I32_EQZ) => {
                let mut x = c.args.pop().unwrap();
                *c = x.args.pop().unwrap();
                true
            }
            Op::Num(opc::I64_NE) if c.args[1].int() == Some(0) && self.b(&c.args[0]) <= 32 => {
                let x = c.args.swap_remove(0);
                *c = Expr::num(opc::WRAP, vec![x]);
                self.rewrite(c);
                true
            }
            _ => false,
        }
    }

    fn select(&self, e: &mut Expr) -> bool {
        if self.condition(&mut e.args[2]) {
            return true;
        }
        if let Some(c) = e.args[2].int() {
            let (wanted, other) = if c != 0 { (0, 1) } else { (1, 0) };
            if Effects::of(&e.args[other]).is_pure() {
                *e = e.args.swap_remove(wanted);
                return true;
            }
            return false;
        }
        if e.args[2].is_num(opc::I32_EQZ) && e.args[..2].iter().all(|a| a.args.is_empty()) {
            e.args.swap(0, 1);
            let mut c = e.args[2].take();
            e.args[2] = c.args.pop().unwrap();
            return true;
        }
        if e.args[0] == e.args[1] && Effects::of(&e.args[0]).is_pure() {
            let fx = Effects::of(&e.args[2]);
            if fx.is_pure() {
                *e = e.args.swap_remove(0);
                return true;
            }
        }
        self.extend_outside(e, 0..2)
    }

    /// `if c { extend a } else { extend b }` is `extend (if c { a } else { b })`. `values` are the
    /// operands that can be the result.
    fn extend_outside(&self, e: &mut Expr, values: std::ops::Range<usize>) -> bool {
        fn value(a: &mut Expr) -> &mut Expr {
            if let Op::Block(_) = a.op { a.args.last_mut().unwrap() } else { a }
        }
        if e.ty != Ty::I64 {
            return false;
        }
        let mut extends = 0;
        for i in values.clone() {
            let a = &mut e.args[i];
            if a.ty == Ty::Never {
                continue;
            }
            if let Op::Block(l) = a.op {
                if a.targets(l) {
                    return false;
                }
            }
            let v = value(a);
            if v.is_num(opc::EXTEND_U) {
                extends += 1;
            } else if !matches!(v.op, Op::I64(c) if (0..1 << 32).contains(&c)) {
                return false;
            }
        }
        if extends == 0 {
            return false;
        }
        for i in values {
            let a = &mut e.args[i];
            if a.ty == Ty::Never {
                continue;
            }
            let v = value(a);
            *v = match v.op {
                Op::I64(c) => Expr::i32(c as i32),
                _ => v.args.pop().unwrap(),
            };
            a.ty = Ty::I32;
        }
        e.ty = Ty::I32;
        *e = Expr::num(opc::EXTEND_U, vec![e.take()]);
        true
    }

    fn if_(&self, e: &mut Expr) -> bool {
        if self.condition(&mut e.args[0]) {
            return true;
        }
        if e.args.len() < 3 {
            return self.nested_ifs(e);
        }
        let c = &mut e.args[0];
        if c.is_num(opc::I32_EQZ) {
            *c = c.args.pop().unwrap();
            e.args.swap(1, 2);
            return true;
        }
        if c.is_num(opc::I64_NE) && c.args[1].int() == Some(0) {
            let x = c.args.swap_remove(0);
            *c = Expr::num(opc::I64_EQZ, vec![x]);
            e.args.swap(1, 2);
            return true;
        }
        if !e.ty.is_value() {
            return false;
        }
        if self.extend_outside(e, 1..3) {
            return true;
        }
        // Both arms are one value each from here on.
        let single = |a: &Expr| a.args.len() == 1 && a.args[0].ty == e.ty;
        if !single(&e.args[1]) || !single(&e.args[2]) {
            return false;
        }
        let (a, b) = (&e.args[1].args[0], &e.args[2].args[0]);
        let c = &e.args[0];
        if e.ty == Ty::I32 && self.b(c) <= 1 {
            let op = match (a.int(), b.int()) {
                (Some(1), Some(0)) => {
                    *e = e.args.swap_remove(0);
                    return true;
                }
                (Some(0), Some(1)) => {
                    *e = self.negated(e.args.swap_remove(0));
                    return true;
                }
                (None, Some(0)) if self.b(a) <= 1 && is_cheap(a, 8) => Some((opc::I32_AND, 1)),
                (Some(1), None) if self.b(b) <= 1 && is_cheap(b, 8) => Some((opc::I32_OR, 2)),
                _ => None,
            };
            if let Some((op, arm)) = op {
                let x = e.args[arm].args.pop().unwrap();
                let c = e.args.swap_remove(0);
                *e = Expr::num(op, vec![c, x]);
                return true;
            }
        }
        if is_cheap(a, 3) && is_cheap(b, 3) {
            let (fa, fb, fc) = (Effects::of(a), Effects::of(b), Effects::of(c));
            if !fa.conflicts_with(&fc) && !fb.conflicts_with(&fc) {
                let b = e.args[2].args.pop().unwrap();
                let a = e.args[1].args.pop().unwrap();
                let c = e.args.swap_remove(0);
                *e = Expr::new(Op::Select, e.ty, vec![a, b, c]);
                return true;
            }
        }
        false
    }

    /// `if a { if b { .. } }` is `if a & b { .. }`, if it does no harm to compute b in any case.
    fn nested_ifs(&self, e: &mut Expr) -> bool {
        let arm = &e.args[1];
        let [inner] = &arm.args[..] else { return false };
        let conditional = (inner.op == Op::If && inner.args.len() == 2) || matches!(inner.op, Op::BrIf(_));
        if !conditional
            || matches!(arm.op, Op::Block(l) if arm.targets(l))
            || self.b(&e.args[0]) > 1
            || self.b(&inner.args[0]) > 1
            || !is_cheap(&inner.args[0], 8)
        {
            return false;
        }
        let mut inner = e.args[1].args.pop().unwrap();
        let both = vec![e.args[0].take(), inner.args[0].take()];
        inner.args[0] = Expr::num(opc::I32_AND, both);
        *e = inner;
        true
    }

    fn num(&self, op: u8, e: &mut Expr) -> bool {
        if e.args.len() == 1 { self.unary(op, e) } else { self.binary(op, e) }
    }

    fn unary(&self, op: u8, e: &mut Expr) -> bool {
        let x = &mut e.args[0];
        match op {
            opc::WRAP => {
                if let Some(c) = x.int() {
                    *e = Expr::i32(c as i32);
                    return true;
                }
                if can_narrow(x, self) && narrowing_cost(x, self) <= 1 {
                    *e = narrowed(x.take(), self);
                    return true;
                }
                false
            }
            opc::EXTEND_U | opc::EXTEND_S => {
                if let Some(c) = x.int() {
                    let c = c as i32;
                    *e = Expr::i64(if op == opc::EXTEND_U { i64::from(c as u32) } else { i64::from(c) });
                    return true;
                }
                if op == opc::EXTEND_S {
                    if self.b(x) <= 31 {
                        e.op = Op::Num(opc::EXTEND_U);
                        return true;
                    }
                    return false;
                }
                if x.is_num(opc::WRAP) && self.b(&x.args[0]) <= 32 {
                    *e = x.args.pop().unwrap();
                    return true;
                }
                if let Op::Load { op, align, off } = x.op {
                    let wide = match op {
                        opc::I32_LOAD => opc::I64_LOAD32_U,
                        opc::I32_LOAD8_U => opc::I64_LOAD8_U,
                        opc::I32_LOAD16_U => opc::I64_LOAD16_U,
                        _ => return false,
                    };
                    let a = x.args.pop().unwrap();
                    *e = Expr::new(Op::Load { op: wide, align, off }, Ty::I64, vec![a]);
                    return true;
                }
                false
            }
            opc::I64_EQZ if x.is_num(opc::EXTEND_U) => {
                e.op = Op::Num(opc::I32_EQZ);
                *x = x.args.pop().unwrap();
                true
            }
            opc::I32_EQZ => {
                if let Some(c) = x.int() {
                    *e = Expr::i32(i32::from(c == 0));
                    return true;
                }
                if x.is_num(opc::I32_EQZ) && self.b(&x.args[0]) > 1 {
                    return false;
                }
                if inverts_free(x) {
                    let mut x = x.take();
                    invert(&mut x, false);
                    *e = x;
                    return true;
                }
                false
            }
            opc::I64_EQZ => {
                if let Some(c) = x.int() {
                    *e = Expr::i32(i32::from(c == 0));
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    fn binary(&self, op: u8, e: &mut Expr) -> bool {
        let w = width(e.args[0].ty);
        let (ca, cb) = (e.args[0].int(), e.args[1].int());
        if let (Some(a), Some(b)) = (ca, cb) {
            if let Some(v) = fold(op, a, b) {
                *e = v;
                return true;
            }
            return false;
        }
        let commutes = matches!(
            op,
            0x46 | 0x47 | 0x51 | 0x52 | 0x6A | 0x6C | 0x71..=0x73 | 0x7C | 0x7E | 0x83..=0x85
        );
        if ca.is_some() {
            if commutes {
                e.args.swap(0, 1);
                return true;
            }
            // c < x is x > c
            if let 0x48..=0x4F | 0x53..=0x5A = op {
                let base = if w == 32 { 0x48 } else { 0x53 };
                e.op = Op::Num(base + [2, 3, 0, 1, 6, 7, 4, 5][(op - base) as usize]);
                e.args.swap(0, 1);
                return true;
            }
        }
        if let Some(c) = cb {
            if self.with_constant(op, w, c, e) {
                return true;
            }
        }
        // (x + c) + y is (x + y) + c
        if let opc::I32_ADD | opc::I64_ADD = op {
            for i in 0..2 {
                if e.args[i].op == e.op && e.args[i].args[1].is_const() && !e.args[1 - i].is_const() {
                    let c = e.args[i].args.pop().unwrap();
                    let x = e.args[i].args.pop().unwrap();
                    e.args[i] = x;
                    let sum = Expr::num(op, std::mem::take(&mut e.args));
                    *e = Expr::num(op, vec![sum, c]);
                    self.rewrite(&mut e.args[0]);
                    return true;
                }
            }
        }
        if let opc::I64_AND | opc::I64_OR | opc::I64_XOR | 0x51..=0x5A = op {
            return self.both_extended(op, e);
        }
        if let opc::I64_ADD | opc::I64_MUL = op {
            // The sum of two that are short is short.
            if e.args.iter().any(|a| a.is_num(opc::EXTEND_U))
                && e.args.iter().all(|a| a.is_num(opc::EXTEND_U) || a.is_const())
                && self.b(e) <= 32
            {
                let args = std::mem::take(&mut e.args).into_iter().map(|a| narrowed(a, self)).collect();
                *e = Expr::num(opc::EXTEND_U, vec![Expr::num(low_half(op).unwrap(), args)]);
                return true;
            }
        }
        false
    }

    /// A 64-bit operator of which both operands have only 32 bits, and know it.
    fn both_extended(&self, op: u8, e: &mut Expr) -> bool {
        let short = |a: &Expr| a.is_num(opc::EXTEND_U) || matches!(a.op, Op::I64(c) if (0..1 << 32).contains(&c));
        if !e.args.iter().any(|a| a.is_num(opc::EXTEND_U)) || !e.args.iter().all(short) {
            return false;
        }
        let args = std::mem::take(&mut e.args).into_iter().map(|a| narrowed(a, self)).collect();
        *e = match op {
            0x51..=0x5A => {
                // (Both are positive: the signed comparisons are the unsigned ones.)
                let op = match op - 0x51 + 0x46 {
                    signed @ (0x48 | 0x4A | 0x4C | 0x4E) => signed + 1,
                    other => other,
                };
                Expr::num(op, args)
            }
            _ => Expr::num(opc::EXTEND_U, vec![Expr::num(low_half(op).unwrap(), args)]),
        };
        true
    }

    /// `x op c`.
    fn with_constant(&self, op: u8, w: u8, c: i64, e: &mut Expr) -> bool {
        let x = &e.args[0];
        let first = |e: &mut Expr| *e = e.args.swap_remove(0);
        let bool_x = self.b(x) <= 1;
        match op {
            opc::I32_ADD | opc::I64_ADD | opc::I32_OR | opc::I64_OR | opc::I32_XOR | opc::I64_XOR
            | opc::I32_SHL | opc::I64_SHL | opc::I32_SHR_U | opc::I64_SHR_U | opc::I32_SHR_S
            | opc::I64_SHR_S | opc::I32_SUB | opc::I64_SUB
                if c == 0 =>
            {
                first(e);
                return true;
            }
            opc::I32_MUL | opc::I64_MUL if c == 1 => {
                first(e);
                return true;
            }
            opc::I32_MUL | opc::I64_MUL if c > 1 && c.count_ones() == 1 => {
                let shl = if w == 32 { opc::I32_SHL } else { opc::I64_SHL };
                *e = Expr::num(shl, vec![e.args.swap_remove(0), constant(w, i64::from(c.trailing_zeros()))]);
                return true;
            }
            opc::I32_SUB | opc::I64_SUB => {
                let add = if w == 32 { opc::I32_ADD } else { opc::I64_ADD };
                *e = Expr::num(add, vec![e.args.swap_remove(0), constant(w, c.wrapping_neg())]);
                return true;
            }
            opc::I32_MUL | opc::I64_MUL | opc::I32_AND | opc::I64_AND if c == 0 => {
                if Effects::of(x).is_pure() {
                    *e = constant(w, 0);
                    return true;
                }
            }
            opc::I32_AND | opc::I64_AND => {
                let bits = self.b(x);
                let all = if bits == 64 { -1 } else { (1i64 << bits).wrapping_sub(1) };
                if c & all == all {
                    first(e);
                    return true;
                }
                if op == opc::I64_AND && c == 0xFFFF_FFFF {
                    let x = e.args.swap_remove(0);
                    let mut low = Expr::num(opc::WRAP, vec![x]);
                    self.rewrite(&mut low);
                    *e = Expr::num(opc::EXTEND_U, vec![low]);
                    return true;
                }
            }
            0x46 | 0x51 if c == 0 => {
                let eqz = if w == 32 { opc::I32_EQZ } else { opc::I64_EQZ };
                *e = Expr::num(eqz, vec![e.args.swap_remove(0)]);
                return true;
            }
            // For 0 and 1: x == 1, x != 0, x > 0 are x; x != 1, x < 1 are !x
            0x46 | 0x51 if c == 1 && bool_x => return self.as_bool(e, false),
            0x47 | 0x52 | 0x4B | 0x56 if c == 0 && bool_x => return self.as_bool(e, false),
            0x47 | 0x52 if c == 1 && bool_x => return self.as_bool(e, true),
            opc::I32_XOR if c == 1 && bool_x => {
                *e = self.negated(e.args.swap_remove(0));
                return true;
            }
            opc::I32_LT_U | opc::I64_LT_U if c == 1 => {
                let eqz = if w == 32 { opc::I32_EQZ } else { opc::I64_EQZ };
                *e = Expr::num(eqz, vec![e.args.swap_remove(0)]);
                return true;
            }
            // x > 0 is x != 0
            0x4B | 0x56 if c == 0 => {
                e.op = Op::Num(if w == 32 { opc::I32_NE } else { opc::I64_NE });
                return true;
            }
            opc::I64_SHL | opc::I64_SHR_U if x.is_num(opc::EXTEND_U) && (0..32).contains(&c) => {
                if self.b(e) <= 32 {
                    let x = e.args[0].args.pop().unwrap();
                    let op = if op == opc::I64_SHL { opc::I32_SHL } else { opc::I32_SHR_U };
                    *e = Expr::num(opc::EXTEND_U, vec![Expr::num(op, vec![x, Expr::i32(c as i32)])]);
                    return true;
                }
            }
            _ => {}
        }
        // (x op a) op b
        let (x_op, a) = match x.op {
            Op::Num(o) if x.args.len() == 2 => (o, x.args[1].int()),
            _ => return false,
        };
        let Some(a) = a else { return false };
        let joined = match op {
            _ if x_op != op => return false,
            opc::I32_ADD | opc::I64_ADD => a.wrapping_add(c),
            opc::I32_AND | opc::I64_AND => a & c,
            opc::I32_OR | opc::I64_OR => a | c,
            opc::I32_XOR | opc::I64_XOR => a ^ c,
            opc::I32_MUL | opc::I64_MUL => a.wrapping_mul(c),
            opc::I32_SHL | opc::I64_SHL | opc::I32_SHR_U | opc::I64_SHR_U => {
                let (a, c) = (a & i64::from(w - 1), c & i64::from(w - 1));
                if a + c >= i64::from(w) {
                    return false;
                }
                a + c
            }
            _ => return false,
        };
        let x = e.args[0].args.swap_remove(0);
        *e = Expr::num(op, vec![x, constant(w, joined)]);
        true
    }

    /// `!x` as a value, 0 or 1. (`invert` is for conditions: it makes `y` of `!y`, whatever `y` is.)
    fn negated(&self, mut x: Expr) -> Expr {
        if x.is_num(opc::I32_EQZ) && self.b(&x.args[0]) > 1 {
            return Expr::num(opc::I32_EQZ, vec![x]);
        }
        invert(&mut x, true);
        x
    }

    /// Replaces `x op c` (an i32) by `x`, which is 0 or 1, or by its opposite.
    fn as_bool(&self, e: &mut Expr, opposite: bool) -> bool {
        let x = e.args.swap_remove(0);
        let mut x = if x.ty == Ty::I64 { Expr::num(opc::WRAP, vec![x]) } else { x };
        self.rewrite(&mut x);
        *e = if opposite { self.negated(x) } else { x };
        true
    }
}

/// The constants that are added up in the 32-bit `a`; nothing if there are none.
fn addend(a: &Expr) -> Option<i64> {
    match a.op {
        Op::I32(c) => Some(i64::from(c)),
        Op::I64(c) => Some(c),
        Op::Num(opc::I32_ADD | opc::I64_ADD) => match (addend(&a.args[0]), addend(&a.args[1])) {
            (None, None) => None,
            (x, y) => Some(x.unwrap_or(0).wrapping_add(y.unwrap_or(0))),
        },
        Op::Num(opc::I32_SHL | opc::I64_SHL) => {
            let k = a.args[1].int()?;
            Some(addend(&a.args[0])?.wrapping_shl(k as u32))
        }
        Op::Num(opc::I32_MUL | opc::I64_MUL) => {
            let k = a.args[1].int()?;
            Some(addend(&a.args[0])?.wrapping_mul(k))
        }
        Op::Num(opc::WRAP) => addend(&a.args[0]),
        _ => None,
    }
}

/// Makes those constants 0.
fn remove_addend(a: &mut Expr) {
    match a.op {
        Op::I32(_) => a.op = Op::I32(0),
        Op::I64(_) => a.op = Op::I64(0),
        Op::Num(opc::I32_ADD | opc::I64_ADD) => {
            remove_addend(&mut a.args[0]);
            remove_addend(&mut a.args[1]);
        }
        Op::Num(opc::I32_SHL | opc::I64_SHL | opc::I32_MUL | opc::I64_MUL) => {
            if a.args[1].is_const() {
                remove_addend(&mut a.args[0]);
            }
        }
        Op::Num(opc::WRAP) => remove_addend(&mut a.args[0]),
        _ => {}
    }
}

/// Whether the low half of `e` can be computed otherwise than by a `wrap` after it.
fn can_narrow(e: &Expr, p: &Peephole) -> bool {
    match e.op {
        Op::I64(_) => true,
        Op::Load { op, .. } => matches!(op, opc::I64_LOAD8_U | opc::I64_LOAD16_U | opc::I64_LOAD32_U),
        Op::Num(opc::EXTEND_U | opc::EXTEND_S) | Op::Select => true,
        Op::Num(opc::I64_SHL) => matches!(e.args[1].int(), Some(0..=31)),
        Op::Num(opc::I64_SHR_U) => matches!(e.args[1].int(), Some(0..=31)) && p.b(&e.args[0]) <= 32,
        Op::Num(op) => low_half(op).is_some(),
        Op::If => e.args.len() == 3,
        Op::Block(l) => !e.targets(l) && !e.args.is_empty(),
        _ => false,
    }
}

/// How many bytes more `narrowed(e)` takes than `e`, which a `wrap` makes 1.
pub fn narrowing_cost(e: &Expr, p: &Peephole) -> i32 {
    if e.ty == Ty::Never {
        return 0;
    }
    if !can_narrow(e, p) {
        return 1;
    }
    let of = |i: usize| narrowing_cost(&e.args[i], p);
    match e.op {
        Op::I64(c) => size_of(&Expr::i32(c as i32)) as i32 - size_of(e) as i32,
        Op::Load { .. } => 0,
        Op::Num(opc::EXTEND_U | opc::EXTEND_S) => -1,
        Op::Num(opc::I64_SHL | opc::I64_SHR_U) => of(0),
        Op::Num(_) | Op::Select => of(0) + of(1),
        Op::If => of(1) + of(2),
        _ => narrowing_cost(e.args.last().unwrap(), p),
    }
}

/// An i32 expression for the low half of `e`.
pub fn narrowed(mut e: Expr, p: &Peephole) -> Expr {
    if e.ty == Ty::Never {
        return e;
    }
    if !can_narrow(&e, p) {
        return Expr::num(opc::WRAP, vec![e]);
    }
    let all = |args: Vec<Expr>| args.into_iter().map(|a| narrowed(a, p)).collect();
    let mut r = match e.op {
        Op::I64(c) => Expr::i32(c as i32),
        Op::Load { op, align, off } => {
            let op = match op {
                opc::I64_LOAD8_U => opc::I32_LOAD8_U,
                opc::I64_LOAD16_U => opc::I32_LOAD16_U,
                _ => opc::I32_LOAD,
            };
            Expr::new(Op::Load { op, align, off }, Ty::I32, e.args)
        }
        Op::Num(opc::EXTEND_U | opc::EXTEND_S) => e.args.pop().unwrap(),
        Op::Num(opc::I64_SHL) => Expr::num(opc::I32_SHL, all(e.args)),
        Op::Num(opc::I64_SHR_U) => Expr::num(opc::I32_SHR_U, all(e.args)),
        Op::Num(op) => Expr::num(low_half(op).unwrap(), all(e.args)),
        _ => {
            let values = match e.op {
                Op::If => 1..3,
                Op::Select => 0..2,
                _ => e.args.len() - 1..e.args.len(),
            };
            for i in values {
                let a = e.args[i].take();
                e.args[i] = narrowed(a, p);
            }
            e.ty = Ty::I32;
            e
        }
    };
    p.rewrite(&mut r);
    r
}
