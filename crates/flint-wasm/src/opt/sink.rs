//! Moves the value of a local to where it is read, so that the expression stands there and not a
//! `local.get`.
//!
//! The pass walks the function in the order in which it runs. A statement `x = value` is taken out
//! and kept pending; the first read of `x` gets the value (as `local.tee` if more reads follow).
//! Before that, whatever the walk meets that may not change places with the value puts the
//! statement back where it was. Next to this, copies and constants (`x = y`, `x = 5`) are
//! remembered, and reads of `x` become reads of `y` or the constant itself.

use super::effects::{self, Effects};
use super::ir::*;
use super::write::size_of;

/// So many statements are pending at most, and so many copies remembered: both are searched at every
/// step, and a function can have a hundred thousand statements. The oldest go first.
const MOST: usize = 128;

pub fn sink(f: &mut Func) {
    let (gets, sets) = local_uses(f);
    let mut s = Sinker {
        params: f.params.len() as u32,
        gets,
        sets,
        pending: Vec::new(),
        restored: Vec::new(),
        copies: Vec::new(),
        log: Vec::new(),
        scope: 0,
        loop_: 0,
        next: 1,
    };
    s.expr(&mut f.body);
    while let Some(p) = s.pending.pop() {
        s.put_back(p);
    }
    let mut restored = s.restored;
    fill(&mut f.body, &mut restored);
}

/// Puts every statement in `restored` back into its hole.
fn fill(e: &mut Expr, restored: &mut [Option<Expr>]) {
    if let Op::Hole(n) = e.op {
        *e = restored[n as usize].take().unwrap_or_else(Expr::nop);
    }
    for a in &mut e.args {
        fill(a, restored);
    }
}

/// A statement `local = value` that has been taken out.
struct Pending {
    local: u32,
    value: Expr,
    fx: Effects,
    hole: u32,
    /// The value is pure and read once, and this is the only assignment: it may go into an arm of
    /// an `if`, and past a branch.
    free: bool,
    scope: u32,
    loop_: u32,
}

/// What a local is known to hold.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Known {
    Const(Op, Ty),
    Local(u32),
    /// `local + constant`, in 32 bits: an address.
    Sum(u32, i32),
}

struct Sinker {
    params: u32,
    gets: Vec<u32>,
    sets: Vec<u32>,
    pending: Vec<Pending>,
    /// By number of the hole: the statement that goes back there.
    restored: Vec<Option<Expr>>,
    copies: Vec<(u32, Known)>,
    /// Every local written so far, in the order of the walk.
    log: Vec<u32>,
    /// The innermost arm and the innermost loop around the place of the walk.
    scope: u32,
    loop_: u32,
    next: u32,
}

impl Sinker {
    fn put_back(&mut self, p: Pending) {
        self.restored[p.hole as usize] = Some(Expr::set(p.local, p.value));
    }

    fn put_back_if(&mut self, mut f: impl FnMut(&Pending) -> bool) {
        let mut i = 0;
        while i < self.pending.len() {
            if f(&self.pending[i]) {
                let p = self.pending.remove(i);
                self.put_back(p);
            } else {
                i += 1;
            }
        }
    }

    /// The walk passes something with these effects.
    fn pass(&mut self, flags: u8) {
        if flags != 0 {
            self.put_back_if(|p| p.fx.conflicts(flags));
        }
    }

    fn pass_write(&mut self, local: u32) {
        self.put_back_if(|p| p.fx.sees_write(local));
        self.forget(local);
        self.log.push(local);
    }

    fn pass_read(&mut self, local: u32) {
        self.put_back_if(|p| p.fx.writes.contains(&local));
    }

    fn forget(&mut self, local: u32) {
        self.copies.retain(|&(l, k)| l != local && !matches!(k, Known::Local(s) | Known::Sum(s, _) if s == local));
    }

    fn known(&self, local: u32) -> Option<Known> {
        self.copies.iter().find(|c| c.0 == local).map(|c| c.1)
    }

    /// `local` now holds `value`.
    fn learn(&mut self, local: u32, value: &Expr) {
        let known = match value.op {
            Op::I32(_) | Op::I64(_) | Op::F32(_) | Op::F64(_) => {
                // Written at each read, or once into a local (2 bytes) with 2 bytes for each read.
                let (n, size) = (self.gets[local as usize] as usize, size_of(value));
                let once = self.sets[local as usize] == 1 && local >= self.params;
                if size > 2 && !(once && n * size <= size + 2 * n) {
                    return;
                }
                Known::Const(value.op, value.ty)
            }
            Op::Get(l) | Op::Tee(l) if l != local => Known::Local(l),
            Op::Num(opc::I32_ADD) => match (&value.args[0].op, value.args[1].op) {
                (&Op::Get(l) | &Op::Tee(l), Op::I32(c)) if l != local && (0..1024).contains(&c) => Known::Sum(l, c),
                _ => return,
            },
            _ => return,
        };
        if self.copies.len() == MOST {
            self.copies.remove(0);
        }
        self.copies.push((local, known));
    }

    fn expr(&mut self, e: &mut Expr) {
        match e.op {
            Op::Get(l) => self.get(e, l),
            Op::Set(l) | Op::Tee(l) => {
                self.expr(&mut e.args[0]);
                if let Some(i) = self.pending.iter().position(|p| p.local == l) {
                    let p = self.pending.remove(i);
                    if p.scope == self.scope && p.loop_ == self.loop_ {
                        // Nobody reads what this one writes over.
                        self.restored[p.hole as usize] = Some(Expr::drop(p.value));
                        self.sets[l as usize] -= 1;
                    } else {
                        self.put_back(p);
                    }
                }
                self.pass_write(l);
                self.learn(l, &e.args[0]);
            }
            Op::Block(l) => {
                let (copies, log, first) = (self.copies.clone(), self.log.len(), self.restored.len() as u32);
                // (Afterwards a branch may be in something pending.)
                let targeted = e.targets(l);
                self.statements(&mut e.args);
                if targeted {
                    // Branches get here from places where less is known.
                    self.put_back_if(|p| p.hole >= first);
                    self.copies = copies;
                    for i in log..self.log.len() {
                        self.forget(self.log[i]);
                    }
                }
            }
            Op::Loop(_) => {
                let mut written = Vec::new();
                e.each(&mut |n| {
                    if let Op::Set(l) | Op::Tee(l) = n.op {
                        written.push(l);
                    }
                });
                written.sort_unstable();
                written.dedup();
                for l in written {
                    self.forget(l);
                }
                self.pass(effects::LOOP);
                let (scope, loop_) = (self.scope, self.loop_);
                self.scope = self.fresh();
                self.loop_ = self.scope;
                let first = self.restored.len() as u32;
                self.statements(&mut e.args);
                self.put_back_if(|p| p.hole >= first);
                (self.scope, self.loop_) = (scope, loop_);
            }
            Op::If => self.if_(e),
            Op::Load { .. } | Op::Store { .. } | Op::SimdLoad { .. } | Op::SimdStore { .. } => {
                self.address(e);
                for a in &mut e.args {
                    self.expr(a);
                }
                self.pass(effects::flags_of_node(e));
            }
            Op::Br(l) | Op::BrIf(l) => {
                for a in &mut e.args {
                    self.expr(a);
                }
                // What is pending does not happen on the other way. After a return nobody misses it.
                self.put_back_if(|p| !(p.free || l == FUNCTION && p.fx.is_pure()));
            }
            _ => {
                for a in &mut e.args {
                    self.expr(a);
                }
                self.pass(effects::flags_of_node(e));
            }
        }
    }

    fn fresh(&mut self) -> u32 {
        self.next += 1;
        self.next
    }

    fn statements(&mut self, list: &mut [Expr]) {
        for s in list {
            self.expr_or_set(s);
        }
    }

    fn expr_or_set(&mut self, s: &mut Expr) {
        let Op::Set(l) = s.op else { return self.expr(s) };
        let first = self.restored.len() as u32;
        self.expr(s);
        let mut value = s.args.pop().unwrap();
        if self.restored.len() as u32 > first {
            // The effects of the value have to be seen whole.
            self.put_back_if(|p| p.hole >= first);
            fill(&mut value, &mut self.restored);
        }
        let hole = self.restored.len() as u32;
        self.restored.push(None);
        s.op = Op::Hole(hole);
        let fx = Effects::of(&value);
        let free = self.sets[l as usize] == 1
            && self.gets[l as usize] == 1
            && l >= self.params
            && fx.flags & effects::SIDE == 0
            && fx.writes.is_empty();
        if self.pending.len() == MOST {
            let oldest = self.pending.remove(0);
            self.put_back(oldest);
        }
        self.pending.push(Pending { local: l, value, fx, hole, free, scope: self.scope, loop_: self.loop_ });
    }

    fn get(&mut self, e: &mut Expr, l: u32) {
        match self.known(l) {
            Some(Known::Const(op, ty)) => {
                self.gets[l as usize] -= 1;
                *e = Expr::new(op, ty, Vec::new());
                return;
            }
            Some(Known::Local(from)) if self.pending.iter().all(|p| p.local != from) => {
                self.gets[l as usize] -= 1;
                self.gets[from as usize] += 1;
                e.op = Op::Get(from);
                return self.get(e, from);
            }
            _ => {}
        }
        let Some(i) = self.pending.iter().position(|p| p.local == l) else {
            return self.pass_read(l);
        };
        let p = self.pending.remove(i);
        let here = p.scope == self.scope && p.loop_ == self.loop_;
        if !(here || p.free && p.loop_ == self.loop_) {
            self.put_back(p);
            return self.pass_read(l);
        }
        // The value is computed here now: everything else pending has to let it pass.
        self.put_back_if(|o| o.fx.conflicts_with(&p.fx));
        for &w in &p.fx.writes {
            self.forget(w);
            self.log.push(w);
        }
        self.gets[l as usize] -= 1;
        if self.gets[l as usize] == 0 {
            self.sets[l as usize] -= 1;
            *e = p.value;
        } else {
            self.put_back_if(|o| o.fx.sees_write(l));
            *e = Expr::new(Op::Tee(l), e.ty, vec![p.value]);
        }
    }

    /// A load or store at `x`, where x is `y + n`, becomes one at `y` with offset n. (An offset
    /// under `LOWEST_ADDRESS` in all; see `peephole::address`.)
    fn address(&mut self, e: &mut Expr) {
        let Op::Get(l) = e.args[0].op else { return };
        let Some(Known::Sum(from, n)) = self.known(l) else { return };
        if self.pending.iter().any(|p| p.local == from) {
            return;
        }
        if let Op::Load { off, .. }
        | Op::Store { off, .. }
        | Op::SimdLoad { off, .. }
        | Op::SimdStore { off, .. } = &mut e.op
        {
            if *off + n as u32 >= 1024 {
                return;
            }
            *off += n as u32;
        }
        self.gets[l as usize] -= 1;
        self.gets[from as usize] += 1;
        e.args[0].op = Op::Get(from);
    }

    fn if_(&mut self, e: &mut Expr) {
        self.expr(&mut e.args[0]);
        let scope = self.scope;
        let before = self.copies.clone();
        let mut after: Option<Vec<(u32, Known)>> = (e.args.len() == 2).then(|| before.clone());
        let mut falls_through = e.args.len() == 2;
        for arm in &mut e.args[1..] {
            self.copies.clone_from(&before);
            self.scope = self.fresh();
            let first = self.restored.len() as u32;
            let comes_back = arm.ty != Ty::Never;
            self.expr(arm);
            self.put_back_if(|p| p.hole >= first);
            if comes_back {
                let here = std::mem::take(&mut self.copies);
                after = Some(match after {
                    Some(a) if falls_through => a.into_iter().filter(|c| here.contains(c)).collect(),
                    _ => here,
                });
                falls_through = true;
            }
        }
        self.scope = scope;
        self.copies = after.unwrap_or_default();
    }
}
