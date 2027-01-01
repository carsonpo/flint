//! Takes away what does nothing: code after a branch, values that are not used, branches to
//! where control goes anyway, blocks nobody branches to. It also gives every node its type again,
//! which the other passes leave as it was.

use super::effects::discard;
use super::ir::*;
use super::peephole::invert;

pub fn clean(f: &mut Func) {
    trim(&mut f.body, &mut vec![FUNCTION]);
    let mut c = Cleaner { uses: label_uses(f), next_label: f.next_label };
    c.expr(&mut f.body);
    f.next_label = c.next_label;
    if f.body.op != Op::Block(FUNCTION) {
        let body = f.body.take();
        f.body = Expr::block(FUNCTION, body.ty, vec![body]);
    }
}

/// Removes each branch to a label of `tails`, the ones whose place control gets to after `e` anyway.
fn trim(e: &mut Expr, tails: &mut Vec<Label>) {
    match e.op {
        Op::Br(l) if tails.contains(&l) => {
            *e = e.args.pop().unwrap_or_else(Expr::nop);
            trim(e, &mut Vec::new());
        }
        Op::BrIf(l) if tails.contains(&l) && e.args.len() == 1 => {
            let mut cond = e.args.pop().unwrap();
            trim(&mut cond, &mut Vec::new());
            *e = Expr::drop(cond);
        }
        Op::Block(l) => {
            tails.push(l);
            trim_list(&mut e.args, tails);
            tails.pop();
        }
        Op::Loop(_) => trim_list(&mut e.args, tails),
        Op::If => {
            trim(&mut e.args[0], &mut Vec::new());
            for arm in &mut e.args[1..] {
                trim(arm, tails);
            }
        }
        _ => {
            for a in &mut e.args {
                trim(a, &mut Vec::new());
            }
        }
    }
}

fn trim_list(list: &mut [Expr], tails: &mut Vec<Label>) {
    if let Some((last, rest)) = list.split_last_mut() {
        for e in rest {
            trim(e, &mut Vec::new());
        }
        trim(last, tails);
    }
}

struct Cleaner {
    /// Branches to each label when the pass began (some may be gone by now).
    uses: Vec<u32>,
    next_label: Label,
}

impl Cleaner {
    fn expr(&mut self, e: &mut Expr) {
        for a in &mut e.args {
            self.expr(a);
        }
        match e.op {
            Op::Block(l) => {
                self.list(e);
                let last = e.args.last().map_or(Ty::None, |x| x.ty);
                if self.uses[l as usize] == 0 {
                    e.ty = last;
                    if e.args.len() == 1 && l != FUNCTION {
                        *e = e.args.pop().unwrap();
                    } else if e.args.is_empty() && l != FUNCTION {
                        *e = Expr::nop();
                    }
                } else if !e.ty.is_value() {
                    e.ty = if last.is_value() { last } else { Ty::None };
                }
            }
            Op::Loop(l) => {
                if self.uses[l as usize] == 0 {
                    e.op = Op::Block(l);
                    return self.block_again(e);
                }
                self.list(e);
                e.ty = e.args.last().map_or(Ty::None, |x| x.ty);
            }
            Op::If => self.branch(e),
            _ => {
                if let Some(i) = e.args.iter().position(|a| a.ty == Ty::Never) {
                    // The operator never runs: what is left is the operands up to that one.
                    let mut args = std::mem::take(&mut e.args);
                    args.truncate(i + 1);
                    let never = args.pop().unwrap();
                    let mut list = Vec::new();
                    for a in args {
                        discard(a, &mut list);
                    }
                    list.push(never);
                    *e = self.sequence(list);
                    self.block_again(e);
                } else if e.op == Op::Drop {
                    let mut list = Vec::new();
                    discard(e.args.pop().unwrap(), &mut list);
                    match list.len() {
                        1 if list[0].op == Op::Drop => *e = list.pop().unwrap(),
                        0 => *e = Expr::nop(),
                        _ => {
                            *e = self.sequence(list);
                            self.expr(e);
                        }
                    }
                }
            }
        }
    }

    /// Cleans a block that took the place of something else; its statements are clean.
    fn block_again(&mut self, e: &mut Expr) {
        if let Op::Block(_) = e.op {
            self.list(e);
            e.ty = e.args.last().map_or(Ty::None, |x| x.ty);
            if e.args.len() == 1 {
                *e = e.args.pop().unwrap();
            }
        }
    }

    fn sequence(&mut self, list: Vec<Expr>) -> Expr {
        let l = self.next_label;
        self.next_label += 1;
        self.uses.push(0);
        let ty = list.last().map_or(Ty::None, |x| x.ty);
        Expr::block(l, ty, list)
    }

    /// The statements of a block or a loop.
    fn list(&mut self, e: &mut Expr) {
        let old = std::mem::take(&mut e.args);
        let mut new: Vec<Expr> = Vec::with_capacity(old.len());
        for s in old {
            self.statement(s, &mut new);
            if new.last().is_some_and(|x| x.ty == Ty::Never) {
                break;
            }
            // (A value in the middle can only be left by a statement that was made into one.)
        }
        let n = new.len();
        if new[..n.saturating_sub(1)].iter().any(|s| s.ty.is_value()) {
            let list = std::mem::take(&mut new);
            for (i, s) in list.into_iter().enumerate() {
                if i + 1 < n { discard(s, &mut new) } else { new.push(s) }
            }
        }
        e.args = new;
    }

    fn statement(&mut self, mut s: Expr, out: &mut Vec<Expr>) {
        match s.op {
            Op::Nop => {}
            Op::Block(l) if self.uses[l as usize] == 0 => {
                for x in s.args {
                    self.statement(x, out);
                    if out.last().is_some_and(|x| x.ty == Ty::Never) {
                        return;
                    }
                }
            }
            Op::If if s.args.len() == 3 => {
                let (a, b) = (s.args[1].ty, s.args[2].ty);
                if a != Ty::Never && b == Ty::Never && invert(&mut s.args[0], false) {
                    s.args.swap(1, 2);
                } else if a != Ty::Never {
                    return out.push(s);
                }
                // The first arm does not come back: the second needs no `else`.
                let rest = s.args.pop().unwrap();
                s.ty = Ty::None;
                self.statement(s, out);
                self.statement(rest, out);
            }
            Op::If => {
                let arm = &s.args[1];
                if let [Expr { op: Op::Br(l), args, .. }] = &arm.args[..] {
                    // (A branch to the end of the arm itself is for the next `trim`.)
                    if args.is_empty() && arm.op != Op::Block(*l) {
                        let l = *l;
                        s.args.truncate(1);
                        s.op = Op::BrIf(l);
                    }
                }
                out.push(s);
            }
            _ => out.push(s),
        }
    }

    fn branch(&mut self, e: &mut Expr) {
        for i in 1..e.args.len() {
            if !matches!(e.args[i].op, Op::Block(_)) {
                // (A block of one statement was replaced by it.)
                let arm = e.args[i].take();
                e.args[i] = if arm.op == Op::Nop { self.sequence(Vec::new()) } else { self.sequence(vec![arm]) };
            }
        }
        if e.args[0].ty == Ty::Never {
            *e = e.args.swap_remove(0);
            return;
        }
        if let Some(c) = e.args[0].int() {
            *e = if c != 0 {
                e.args.swap_remove(1)
            } else if e.args.len() == 3 {
                e.args.pop().unwrap()
            } else {
                Expr::nop()
            };
            return;
        }
        if e.args.len() == 3 && e.args[2].args.is_empty() {
            e.args.pop();
        }
        if e.args.len() == 3 && e.args[1].args.is_empty() {
            invert(&mut e.args[0], true);
            e.args.remove(1);
        }
        if e.args.len() == 2 && e.args[1].args.is_empty() {
            *e = Expr::drop(e.args.swap_remove(0));
            return self.expr(e);
        }
        e.ty = match &e.args[1..] {
            [a, b] => match (a.ty, b.ty) {
                (Ty::Never, t) | (t, Ty::Never) => t,
                (a, _) => a,
            },
            _ => Ty::None,
        };
    }
}
