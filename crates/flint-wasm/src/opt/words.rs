//! Copies of structs, word by word, become calls of a function, and so do runs of zeros.
//!
//! The function does what the statements did: one word after the other, each loaded and stored before
//! the next. (`memory.copy` would do something else where the two places overlap, and for a few
//! words engines take longer to call it.)

use super::ir::*;
use super::module::Program;
use std::collections::BTreeMap;

/// Shorter runs stay as they are.
const SHORTEST: usize = 3;

/// A length that is used so often gets a function of its own, without the loop: a caller needs no
/// length then, and the few words of a struct take less time. Longer runs always take the loop.
const OFTEN: usize = 2;
const LONGEST_STRAIGHT: i32 = 12 * 8;

pub fn outline_copies(p: &mut Program) {
    let first = (p.imports.len() + p.funcs.len()) as u32;
    let (copy, fill) = (first, first + 1);
    let mut uses: BTreeMap<(u32, i32), usize> = BTreeMap::new();
    for f in &mut p.funcs {
        f.body.each_mut(&mut |e| {
            if let Op::Block(_) | Op::Loop(_) = e.op {
                statements(&mut e.args, copy, fill, &mut uses);
            }
        });
    }
    if uses.is_empty() {
        return;
    }
    uses.retain(|&(_, bytes), n| *n >= OFTEN && bytes <= LONGEST_STRAIGHT);
    let straight: Vec<(u32, i32)> = uses.into_keys().collect();
    for f in &mut p.funcs {
        f.body.each_mut(&mut |e| {
            let Op::Call(to) = e.op else { return };
            let Some(Op::I32(bytes)) = e.args.last().map(|a| a.op) else { return };
            if let Some(i) = straight.iter().position(|&s| s == (to, bytes)) {
                e.args.pop();
                e.op = Op::Call(first + 2 + i as u32);
            }
        });
    }
    p.funcs.extend([counted_loop(3, copied), counted_loop(2, zeros)]);
    p.funcs.extend(straight.iter().map(|&(to, bytes)| {
        let n = bytes as u32 / 8;
        if to == copy { function(2, copied(n)) } else { function(1, zeros(n)) }
    }));
    p.exported.resize(p.imports.len() + p.funcs.len(), false);
}

/// One statement of a run: `*(to + to_off) = *(from + from_off)`, or `= 0` if there is no `from`.
struct Word<'a> {
    to: &'a Expr,
    to_off: u32,
    from: Option<(&'a Expr, u32)>,
}

/// `a + off` without the constant that `a` may end in. (The emitter computes every address with
/// `i32.add`, which wraps around; the offsets of loads and stores are parts of those sums.)
fn base(a: &Expr, off: u32) -> (&Expr, u32) {
    match (a.op, &a.args[..]) {
        (Op::Num(opc::I32_ADD), [x, Expr { op: Op::I32(c), .. }]) => (x, off.wrapping_add(*c as u32)),
        _ => (a, off),
    }
}

fn word(s: &Expr) -> Option<Word<'_>> {
    let Op::Store { op: opc::I64_STORE, off: to_off, .. } = s.op else { return None };
    let [to, v] = &s.args[..] else { return None };
    let (to, to_off) = base(to, to_off);
    let from = match v.op {
        Op::I64(0) => None,
        Op::Load { op: opc::I64_LOAD, off, .. } => Some(base(&v.args[0], off)),
        _ => return None,
    };
    if let Some((Expr { op: Op::Tee(l), .. }, _)) = from {
        if to.any(&mut |e| e.op == Op::Get(*l)) {
            return None; // `to` is something else from the second word on
        }
    }
    Some(Word { to, to_off, from })
}

/// Whether the address `next` is the one that `first` was, once `first` has been computed.
fn same_address(first: &Expr, next: &Expr) -> bool {
    match (first.op, next.op) {
        (Op::Get(a) | Op::Tee(a), Op::Get(b)) => a == b,
        (Op::Num(opc::WRAP), Op::Num(opc::WRAP)) => same_address(&first.args[0], &next.args[0]),
        _ => false,
    }
}

fn run_length(list: &[Expr]) -> usize {
    let Some(first) = list.first().and_then(word) else { return 0 };
    let mut n = 1;
    while let Some(w) = list.get(n).and_then(word) {
        let by = 8 * n as u32;
        let follows = same_address(first.to, w.to)
            && w.to_off == first.to_off.wrapping_add(by)
            && match (first.from, w.from) {
                (None, None) => true,
                (Some((a, off)), Some((b, next))) => same_address(a, b) && next == off.wrapping_add(by),
                _ => false,
            };
        if !follows {
            break;
        }
        n += 1;
    }
    n
}

fn at_offset(a: Expr, off: u32) -> Expr {
    let (x, off) = base(&a, off);
    let a = x.clone();
    if off == 0 { a } else { Expr::num(opc::I32_ADD, vec![a, Expr::i32(off as i32)]) }
}

fn statements(list: &mut Vec<Expr>, copy: u32, fill: u32, uses: &mut BTreeMap<(u32, i32), usize>) {
    let mut i = 0;
    while i < list.len() {
        let n = run_length(&list[i..]);
        if n >= SHORTEST {
            let mut s = list.drain(i..i + n).next().unwrap();
            let Op::Store { off, .. } = s.op else { unreachable!() };
            let v = s.args.pop().unwrap();
            let mut args = vec![at_offset(s.args.pop().unwrap(), off)];
            let mut to = fill;
            if let Op::Load { off, .. } = v.op {
                args.extend(v.args.into_iter().map(|a| at_offset(a, off)));
                to = copy;
            }
            let bytes = 8 * n as i32;
            args.push(Expr::i32(bytes));
            *uses.entry((to, bytes)).or_default() += 1;
            list.insert(i, Expr::new(Op::Call(to), Ty::None, args));
        }
        i += 1;
    }
}

/// What `some` does for the first few words, for all of them: four at a time, then one at a time.
/// The last parameter is the number of bytes, and the others are addresses.
///
/// `loop { if n >= 32 { four words; n -= 32; continue } } loop { if n { one word; .. } }`
fn counted_loop(params: u32, some: fn(u32) -> Vec<Expr>) -> Func {
    let n = params - 1;
    let add = |l: u32, by: i32| {
        let sum = Expr::num(opc::I32_ADD, vec![Expr::get(l, Ty::I32), Expr::i32(by)]);
        Expr::set(l, sum)
    };
    let turns = |label: Label, words: u32, more: Expr| {
        let by = 8 * words as i32;
        let mut list = some(words);
        list.extend((0..n).map(|l| add(l, by)));
        list.extend([add(n, -by), Expr::br(label)]);
        let arm = Expr::block(label + 1, Ty::Never, list);
        Expr::new(Op::Loop(label), Ty::None, vec![Expr::new(Op::If, Ty::None, vec![more, arm])])
    };
    let left = || Expr::get(n, Ty::I32);
    let four = Expr::num(opc::I32_LT_U, vec![Expr::i32(31), left()]);
    function(params as usize, vec![turns(1, 4, four), turns(3, 1, left())])
}

fn function(params: usize, list: Vec<Expr>) -> Func {
    Func {
        params: vec![Ty::I32; params],
        result: Ty::None,
        locals: vec![Ty::I32; params],
        body: Expr::block(FUNCTION, Ty::None, list),
        next_label: 5,
    }
}

fn store(word: u32, v: Expr) -> Expr {
    let op = Op::Store { op: opc::I64_STORE, align: 3, off: 8 * word };
    Expr::new(op, Ty::None, vec![Expr::get(0, Ty::I32), v])
}

/// The first `n` words at the second parameter go to the first.
fn copied(n: u32) -> Vec<Expr> {
    let load = |w| Op::Load { op: opc::I64_LOAD, align: 3, off: 8 * w };
    (0..n).map(|w| store(w, Expr::new(load(w), Ty::I64, vec![Expr::get(1, Ty::I32)]))).collect()
}

fn zeros(n: u32) -> Vec<Expr> {
    (0..n).map(|w| store(w, Expr::i64(0))).collect()
}
