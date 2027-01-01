//! Gives `if`s and blocks a value, where each of their ends writes the same local or leaves in the
//! same way: `if c { x = a } else { x = b }` becomes `x = if c { a } else { b }`.

use super::ir::*;
use super::peephole::invert;

pub fn lift(f: &mut Func) {
    let uses = label_uses(f);
    let locals = f.locals.clone();
    let mut next_label = f.next_label;
    f.body.each_mut(&mut |e| match e.op {
        Op::If => {
            let here = e.take();
            *e = lift_if(here, &uses, &locals, &mut next_label);
        }
        Op::Block(l) if l != FUNCTION && uses[l as usize] > 0 && !e.ty.is_value() => {
            let here = e.take();
            let here = lift_block(here, l, uses[l as usize], &locals);
            *e = if uses[l as usize] == 1 { without_exit(here, l, &mut next_label) } else { here };
        }
        _ => {}
    });
    f.next_label = next_label;
}

/// The last statement of an arm, if control gets to the end of the arm by it alone.
fn last_of<'a>(arm: &'a Expr, uses: &[u32]) -> Option<&'a Expr> {
    match arm.op {
        Op::Block(l) if uses[l as usize] == 0 => arm.args.last(),
        _ => None,
    }
}

fn lift_if(mut e: Expr, uses: &[u32], locals: &[Ty], next_label: &mut Label) -> Expr {
    if e.args.len() != 3 {
        return e;
    }
    // What both arms end in comes after the `if`.
    let mut common = Vec::new();
    while let (Some(a), Some(b)) = (last_of(&e.args[1], uses), last_of(&e.args[2], uses)) {
        if a != b || a.ty.is_value() {
            break;
        }
        for arm in &mut e.args[1..] {
            common.extend(arm.args.pop());
            arm.ty = arm.args.last().map_or(Ty::None, |s| s.ty);
        }
        common.pop();
    }
    if !common.is_empty() {
        e.ty = Ty::None;
        common.push(e);
        common.reverse();
        *next_label += 1;
        return Expr::block(*next_label - 1, common.last().unwrap().ty, common);
    }
    let (Some(a), Some(b)) = (last_of(&e.args[1], uses), last_of(&e.args[2], uses)) else { return e };
    let (op, ty) = match (a.op, b.op) {
        (Op::Set(x), Op::Set(y)) if x == y => (a.op, locals[x as usize]),
        (Op::Set(x), _) if b.ty == Ty::Never => (a.op, locals[x as usize]),
        (_, Op::Set(x)) if a.ty == Ty::Never => (b.op, locals[x as usize]),
        (Op::Br(x), Op::Br(y)) if x == y && a.args.len() == 1 && b.args.len() == 1 => (a.op, a.args[0].ty),
        (Op::Drop, Op::Drop) if a.args[0].ty == b.args[0].ty => (a.op, a.args[0].ty),
        _ => return e,
    };
    let outer = if matches!(op, Op::Br(_)) { Ty::Never } else { Ty::None };
    for arm in &mut e.args[1..] {
        let last = arm.args.last_mut().unwrap();
        if last.op == op {
            *last = last.args.pop().unwrap();
            arm.ty = ty;
        }
    }
    e.ty = ty;
    Expr::new(op, outer, vec![e])
}

/// For a block whose every branch comes right after `x = v`, and that ends in one: the branches
/// bring the value along.
fn lift_block(mut e: Expr, l: Label, uses: u32, locals: &[Ty]) -> Expr {
    let Some(last) = e.args.last() else { return e };
    let mut local = if let Op::Set(x) = last.op { Some(x) } else { None };
    if local.is_none() && last.ty != Ty::Never {
        return e;
    }
    let mut found = 0;
    let mut same = true;
    e.each(&mut |n| {
        if !matches!(n.op, Op::Block(_) | Op::Loop(_)) {
            return;
        }
        for pair in n.args.windows(2) {
            if let (Op::Set(x), Op::Br(t)) = (pair[0].op, pair[1].op) {
                if t == l {
                    found += 1;
                    same &= *local.get_or_insert(x) == x;
                }
            }
        }
    });
    let Some(x) = local else { return e };
    if !same || found != uses {
        return e;
    }
    let ty = locals[x as usize];
    if e.args.last().is_some_and(|s| s.op == Op::Set(x)) {
        let last = e.args.last_mut().unwrap();
        *last = last.args.pop().unwrap();
    }
    e.each_mut(&mut |n| {
        if !matches!(n.op, Op::Block(_) | Op::Loop(_)) {
            return;
        }
        let mut i = 1;
        while i < n.args.len() {
            if n.args[i].op == Op::Br(l) && n.args[i].args.is_empty() {
                let mut set = n.args.remove(i - 1);
                n.args[i - 1].args.push(set.args.pop().unwrap());
            } else {
                i += 1;
            }
        }
    });
    e.ty = ty;
    Expr::set(x, e)
}

/// For a block with one branch to its end, a `br_if` in its own list or in that of a loop it ends
/// in: what the branch skips goes into an `if`, and the block needs no label.
///
/// `block $l { a; br_if $l c; b }` becomes `a; if !c { b }`, and `while` loops, which are
/// `block $l { loop $m { br_if $l c; b; br $m } }`, become `loop $m { if !c { b; br $m } }`.
fn without_exit(mut e: Expr, l: Label, next_label: &mut Label) -> Expr {
    let Op::Block(_) = e.op else { return e };
    let in_loop = matches!(e.args.last(), Some(Expr { op: Op::Loop(_), .. }));
    let exit = |s: &Expr| s.op == Op::BrIf(l) && s.args.len() == 1;
    let list = if in_loop && !e.args.iter().any(exit) { &mut e.args.last_mut().unwrap().args } else { &mut e.args };
    let Some(at) = list.iter().position(exit) else { return e };
    let rest = list.split_off(at + 1);
    let mut cond = list.pop().unwrap().args.pop().unwrap();
    invert(&mut cond, true);
    let ty = rest.last().map_or(Ty::None, |s| s.ty);
    *next_label += 1;
    list.push(Expr::new(Op::If, Ty::None, vec![cond, Expr::block(*next_label - 1, ty, rest)]));
    e
}

/// Turns `x = if c { a } else { x }` into `if c { x = a }`.
pub fn lower_kept_values(f: &mut Func) {
    f.body.each_mut(&mut |e| {
        let Op::Set(x) = e.op else { return };
        let v = &mut e.args[0];
        if v.op != Op::If {
            return;
        }
        let keeps = |arm: &Expr| matches!(&arm.args[..], [Expr { op: Op::Get(y), .. }] if *y == x);
        let (kept, other) = if keeps(&v.args[2]) {
            (2, 1)
        } else if keeps(&v.args[1]) && invert(&mut v.args[0].clone(), false) {
            (1, 2)
        } else {
            return;
        };
        let Op::Block(l) = v.args[other].op else { return };
        if v.args[other].targets(l) {
            return;
        }
        let mut v = e.args.pop().unwrap();
        if kept == 1 {
            invert(&mut v.args[0], false);
        }
        let mut arm = v.args.swap_remove(other);
        if arm.ty != Ty::Never {
            let value = arm.args.pop().unwrap();
            arm.args.push(Expr::set(x, value));
            arm.ty = Ty::None;
        }
        let cond = v.args.swap_remove(0);
        *e = Expr::new(Op::If, Ty::None, vec![cond, arm]);
    });
}
