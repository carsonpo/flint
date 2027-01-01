//! How large values can be: for each expression, how many of its low bits may be set.
//!
//! Flint's integers all have 64 bits in the IR. Most of them are known to be small (a byte that was
//! loaded, a comparison, a 32-bit address), and that is what lets them go into 32-bit locals.

use super::ir::*;

/// What is known of the values of the locals, and of what functions return.
#[derive(Debug, Clone, Default)]
pub struct Bits {
    /// Bits of each local; empty if nothing is known.
    pub locals: Vec<u8>,
}

pub fn width(ty: Ty) -> u8 {
    if ty == Ty::I32 { 32 } else { 64 }
}

/// What is known across functions: bits of each function's result and parameters.
#[derive(Debug, Clone, Default)]
pub struct Known {
    pub results: Vec<u8>,
    pub params: Vec<Vec<u8>>,
}

impl Bits {
    /// Finds the bits of each local of `f`: no local has more than the largest value put in it.
    pub fn of(f: &Func, index: Option<usize>, known: &Known) -> Bits {
        let mut b = Bits { locals: vec![0; f.locals.len()] };
        for (i, &ty) in f.params.iter().enumerate() {
            let limit = index.and_then(|n| known.params.get(n)).map_or(64, |p| p[i]);
            b.locals[i] = width(ty).min(limit);
        }
        // A value that grows with each round (a counter) gets its full width after a few.
        for round in 0.. {
            let mut next = b.locals.clone();
            f.body.each(&mut |e| {
                if let Op::Set(l) | Op::Tee(l) = e.op {
                    next[l as usize] = next[l as usize].max(b.bits(&e.args[0], known));
                }
            });
            if next == b.locals {
                return b;
            }
            if round >= 4 {
                for (l, n) in next.iter_mut().enumerate() {
                    if *n != b.locals[l] {
                        *n = width(f.locals[l]);
                    }
                }
            }
            b.locals = next;
        }
        b
    }

    /// An upper bound: `e < 2^bits`.
    pub fn bits(&self, e: &Expr, known: &Known) -> u8 {
        let w = width(e.ty);
        let of = |i: usize| self.bits(&e.args[i], known);
        let c = |i: usize| e.args[i].int();
        match e.op {
            Op::I32(v) => 32 - v.leading_zeros() as u8,
            Op::I64(v) => 64 - v.leading_zeros() as u8,
            Op::Get(l) => self.locals.get(l as usize).copied().unwrap_or(w).min(w),
            Op::Tee(_) => of(0),
            Op::Call(f) => known.results.get(f as usize).copied().unwrap_or(w).min(w),
            Op::Load { op, .. } => match op {
                opc::I32_LOAD8_U | opc::I64_LOAD8_U => 8,
                opc::I32_LOAD16_U | opc::I64_LOAD16_U => 16,
                opc::I64_LOAD32_U => 32,
                _ => w,
            },
            Op::Simd(0x53) => 1,
            Op::Simd(0x64) => 16,
            Op::Select => of(0).max(of(1)),
            Op::If if e.args.len() == 3 => of(1).max(of(2)),
            Op::Block(l) if !e.targets(l) => e.args.last().map_or(0, |x| self.bits(x, known)),
            Op::Br(_) | Op::Unreachable => 0,
            Op::Num(op) => match op {
                0x45..=0x66 => 1,
                // clz, ctz, popcnt
                0x67..=0x69 => 6,
                0x79..=0x7B => 7,
                opc::EXTEND_U => of(0),
                opc::WRAP => of(0).min(32),
                opc::I32_AND | opc::I64_AND => of(0).min(of(1)),
                opc::I32_OR | opc::I64_OR | opc::I32_XOR | opc::I64_XOR => of(0).max(of(1)),
                opc::I32_ADD | opc::I64_ADD => w.min(of(0).max(of(1)).saturating_add(1)),
                opc::I32_MUL | opc::I64_MUL => w.min(of(0).saturating_add(of(1))),
                opc::I32_SHL | opc::I64_SHL => match c(1) {
                    Some(k) => w.min(of(0).saturating_add(k as u8 & (w - 1))),
                    None => w,
                },
                opc::I32_SHR_U | opc::I64_SHR_U => match c(1) {
                    Some(k) => of(0).saturating_sub(k as u8 & (w - 1)),
                    None => of(0),
                },
                opc::I64_DIV_U => match c(1) {
                    Some(k) if k > 0 => of(0).saturating_sub(63 - k.leading_zeros() as u8),
                    _ => of(0),
                },
                opc::I64_REM_U | opc::I32_REM_U => of(0).min(of(1)),
                _ => w,
            },
            _ => w,
        }
    }
}

/// Whether `e` is 0 or 1, by its form alone.
pub fn is_bool(e: &Expr) -> bool {
    match e.op {
        Op::Num(0x45..=0x66) | Op::Simd(0x53) => true,
        Op::I32(v) => v == 0 || v == 1,
        Op::Num(opc::I32_AND) => is_bool(&e.args[0]) || is_bool(&e.args[1]),
        Op::Num(opc::I32_OR | opc::I32_XOR) => is_bool(&e.args[0]) && is_bool(&e.args[1]),
        _ => false,
    }
}
