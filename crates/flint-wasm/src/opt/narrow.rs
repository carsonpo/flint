//! Puts 64-bit values into 32-bit locals, parameters and results where that saves conversions.
//!
//! In the IR every integer has 64 bits, and a pointer that goes through a struct is one too. A
//! local can have 32 if all it ever holds is less than 2^32, or if only the low halves are read.

use super::bits::{Bits, Known};
use super::ir::*;
use super::peephole::{Peephole, narrowing_cost};

/// For each local, what a change to 32 bits would do.
struct Tally {
    /// Bytes more at the writes and reads.
    cost: Vec<i32>,
    /// It is read otherwise than for its low half.
    whole: Vec<bool>,
    bits: Bits,
}

/// How many bytes it costs to give `e` (an `extend`) to `parent`, which wanted 64 bits.
fn cost_of_extending(parent: &Expr, other: Option<&Expr>, bits: &dyn Fn(&Expr) -> u8) -> i32 {
    let short = |e: &Expr| e.is_num(opc::EXTEND_U) || matches!(e.op, Op::I64(c) if (0..1 << 32).contains(&c));
    match parent.op {
        Op::Num(opc::WRAP) => -1,
        Op::Num(opc::I64_EQZ) => 0,
        Op::Store { op: opc::I64_STORE8 | opc::I64_STORE16 | opc::I64_STORE32, .. } => 0,
        Op::Num(0x51..=0x5A) => match other {
            Some(o) if o.is_num(opc::EXTEND_U) => -1,
            Some(o) if short(o) => 0,
            // (Another one that will be short.)
            Some(o) if matches!(o.op, Op::Get(_)) && bits(o) <= 32 => 0,
            _ => 1,
        },
        _ => 1,
    }
}

/// Whether `parent` sees more of its 64-bit operand than the low half.
fn reads_whole(parent: &Expr) -> bool {
    !matches!(
        parent.op,
        Op::Num(opc::WRAP)
            | Op::Store { op: opc::I64_STORE8 | opc::I64_STORE16 | opc::I64_STORE32, .. }
            | Op::Drop
    )
}

fn tally(f: &Func, index: usize, known: &Known) -> Tally {
    let n = f.locals.len();
    let p = Peephole { bits: Bits::of(f, Some(index), known), known };
    let mut t = Tally { cost: vec![0; n], whole: vec![false; n], bits: Bits::default() };
    f.body.each(&mut |e| {
        if let Op::Set(l) | Op::Tee(l) = e.op {
            if f.locals[l as usize] == Ty::I64 {
                let from_short = matches!(e.args[0].op, Op::Get(y) if p.bits.locals[y as usize] <= 32);
                t.cost[l as usize] += if from_short { 0 } else { narrowing_cost(&e.args[0], &p) };
            }
        }
        for (i, a) in e.args.iter().enumerate() {
            let (Op::Get(l) | Op::Tee(l)) = a.op else { continue };
            if f.locals[l as usize] != Ty::I64 {
                continue;
            }
            let other = if e.args.len() == 2 { e.args.get(1 - i) } else { None };
            let to_short = matches!(e.op, Op::Set(y) if p.bits.locals[y as usize] <= 32);
            let c = if to_short { 0 } else { cost_of_extending(e, other, &|x| p.bits.bits(x, known)) };
            t.cost[l as usize] += c;
            t.whole[l as usize] |= reads_whole(e);
        }
    });
    t.bits = p.bits;
    t
}

/// Changes the type of local `l` to i32.
fn change(f: &mut Func, l: u32) {
    f.locals[l as usize] = Ty::I32;
    f.body.each_mut(&mut |e| match e.op {
        Op::Get(x) if x == l => {
            *e = Expr::num(opc::EXTEND_U, vec![Expr::get(l, Ty::I32)]);
        }
        Op::Set(x) | Op::Tee(x) if x == l => {
            let v = e.args.pop().unwrap();
            e.args.push(Expr::num(opc::WRAP, vec![v]));
            if e.op == Op::Tee(l) {
                e.ty = Ty::I32;
                *e = Expr::num(opc::EXTEND_U, vec![e.take()]);
            }
        }
        _ => {}
    });
}

/// Narrows the locals of `f` that are not parameters.
pub fn narrow_locals(f: &mut Func, index: usize, known: &Known) {
    let t = tally(f, index, known);
    for l in f.params.len()..f.locals.len() {
        let can = f.locals[l] == Ty::I64 && (t.bits.locals[l] <= 32 || !t.whole[l]);
        if can && t.cost[l] < 0 {
            change(f, l as u32);
        }
    }
}

/// What the callers of each function do: for a parameter, the bytes its narrowing costs them and
/// the bits it can have; for the result, the same.
struct Calls {
    args: Vec<Vec<(i32, u8)>>,
    result_cost: Vec<i32>,
    result_whole: Vec<bool>,
}

/// Narrows the parameters and results of the functions that are only called from here.
/// `first` is the index of the first function with a body, `fixed` says whose type must stay.
pub fn narrow_signatures(funcs: &mut [Func], first: usize, fixed: &[bool], known: &Known) {
    let total = first + funcs.len();
    let mut calls = Calls {
        args: vec![Vec::new(); total],
        result_cost: vec![0; total],
        result_whole: vec![false; total],
    };
    for (i, f) in funcs.iter().enumerate() {
        calls.args[first + i] = vec![(0, 0); f.params.len()];
    }
    for (i, f) in funcs.iter().enumerate() {
        let p = Peephole { bits: Bits::of(f, Some(first + i), known), known };
        f.body.each(&mut |e| {
            if let Op::Call(to) = e.op {
                let to = to as usize;
                for (slot, a) in calls.args[to].iter_mut().zip(&e.args) {
                    slot.0 += narrowing_cost(a, &p);
                    slot.1 = slot.1.max(p.bits.bits(a, known));
                }
            }
            for (i, a) in e.args.iter().enumerate() {
                if let Op::Call(to) = a.op {
                    let other = if e.args.len() == 2 { e.args.get(1 - i) } else { None };
                    let c = match e.op {
                        Op::Drop => 0,
                        _ => cost_of_extending(e, other, &|x| p.bits.bits(x, known)),
                    };
                    calls.result_cost[to as usize] += c;
                    calls.result_whole[to as usize] |= reads_whole(e);
                }
            }
        });
    }
    // What changes: (function, parameters), and whether the result does.
    let mut changed: Vec<(Vec<bool>, bool)> = vec![(Vec::new(), false); total];
    let mut any = false;
    for (i, f) in funcs.iter_mut().enumerate() {
        let index = first + i;
        if fixed[index] {
            continue;
        }
        let t = tally(f, index, known);
        let mut narrow = vec![false; f.params.len()];
        for (l, n) in narrow.iter_mut().enumerate() {
            let (cost, bits) = calls.args[index][l];
            // (The function may write something larger into it.)
            let bits = bits.max(t.bits.locals[l]);
            let can = f.params[l] == Ty::I64 && (bits <= 32 || !t.whole[l]);
            *n = can && t.cost[l] + cost < 0;
        }
        let mut result = false;
        if f.result == Ty::I64 && (known.results[index] <= 32 || !calls.result_whole[index]) {
            let p = Peephole { bits: t.bits, known };
            let mut cost = calls.result_cost[index];
            each_result(f, &mut |v| cost += narrowing_cost(v, &p));
            result = cost < 0;
        }
        for (l, _) in narrow.iter().enumerate().filter(|n| *n.1) {
            change(f, l as u32);
            f.params[l] = Ty::I32;
        }
        if result {
            f.result = Ty::I32;
            each_result(f, &mut |v| {
                if v.ty != Ty::Never {
                    *v = Expr::num(opc::WRAP, vec![v.take()]);
                }
            });
        }
        any |= result || narrow.contains(&true);
        changed[index] = (narrow, result);
    }
    if any {
        for f in funcs {
            f.body.each_mut(&mut |e| {
                let Op::Call(to) = e.op else { return };
                let (params, result) = &changed[to as usize];
                for (a, _) in e.args.iter_mut().zip(params).filter(|x| *x.1) {
                    *a = Expr::num(opc::WRAP, vec![a.take()]);
                }
                if *result {
                    e.ty = Ty::I32;
                    *e = Expr::num(opc::EXTEND_U, vec![e.take()]);
                }
            });
        }
    }
}

/// Calls `visit` for each value `f` returns.
fn each_result(f: &mut Func, visit: &mut impl FnMut(&mut Expr)) {
    f.body.each_mut(&mut |e| {
        if e.op == Op::Br(FUNCTION) {
            if let Some(v) = e.args.last_mut() {
                visit(v);
            }
        }
    });
    if f.body.ty.is_value() {
        visit(f.body.args.last_mut().unwrap());
        f.body.ty = f.result;
    }
}

/// Finds the bits of what functions return and are given.
pub fn learn(funcs: &[Func], first: usize, fixed: &[bool], known: &Known) -> Known {
    let total = first + funcs.len();
    let mut new = Known { results: vec![64; total], params: vec![Vec::new(); total] };
    for (i, f) in funcs.iter().enumerate() {
        let of = if fixed[first + i] { 64 } else { 0 };
        new.params[first + i] = vec![of; f.params.len()];
    }
    for (i, f) in funcs.iter().enumerate() {
        let bits = Bits::of(f, Some(first + i), known);
        let mut result = match f.body.args.last() {
            Some(last) if last.ty.is_value() => bits.bits(last, known),
            _ => 0,
        };
        f.body.each(&mut |e| match e.op {
            Op::Br(FUNCTION) if !e.args.is_empty() => result = result.max(bits.bits(&e.args[0], known)),
            Op::Call(to) => {
                for (slot, a) in new.params[to as usize].iter_mut().zip(&e.args) {
                    *slot = (*slot).max(bits.bits(a, known));
                }
            }
            _ => {}
        });
        new.results[first + i] = result;
    }
    new
}
