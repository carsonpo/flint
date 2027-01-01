//! What is done with functions as a whole: parameters nobody needs, functions that are the same,
//! functions with one caller, and their order.

use super::effects::Effects;
use super::ir::*;
use super::read::Signature;
use super::write::{size_of, write_body};
use std::collections::BTreeMap;

pub struct Program {
    /// Imported functions come first; they have no body.
    pub imports: Vec<Signature>,
    pub funcs: Vec<Func>,
    /// By index of the function: it is called from outside, or its type must stay for another reason.
    pub exported: Vec<bool>,
}

impl Program {
    fn first(&self) -> usize {
        self.imports.len()
    }

    /// How many calls go to each function.
    fn calls(&self) -> Vec<u32> {
        let mut n = vec![0; self.first() + self.funcs.len()];
        for f in &self.funcs {
            f.body.each(&mut |e| {
                if let Op::Call(to) = e.op {
                    n[to as usize] += 1;
                }
            });
        }
        n
    }

    /// Takes out parameters that are not read, or that are the same constant in every call, and
    /// results that no caller wants.
    pub fn remove_unused_parameters(&mut self) {
        let first = self.first();
        // What every call gives for a parameter: nothing yet, one constant, or several things.
        #[derive(Clone, PartialEq)]
        enum Given {
            Nothing,
            One(Op, Ty),
            Many,
        }
        let mut given: Vec<Vec<Given>> = vec![Vec::new(); first];
        given.extend(self.funcs.iter().map(|f| vec![Given::Nothing; f.params.len()]));
        // The last arguments with an effect have nowhere to go.
        let mut stuck: Vec<Vec<bool>> = given.iter().map(|g| vec![false; g.len()]).collect();
        let mut wanted = vec![false; given.len()];
        for f in &self.funcs {
            f.body.each(&mut |e| {
                if let Op::Call(to) = e.op {
                    for (i, a) in e.args.iter().enumerate() {
                        if given[to as usize].is_empty() {
                            continue;
                        }
                        let now = if a.is_const() { Given::One(a.op, a.ty) } else { Given::Many };
                        let was = &mut given[to as usize][i];
                        *was = if *was == Given::Nothing || *was == now { now } else { Given::Many };
                        stuck[to as usize][i] |= !Effects::of(a).is_pure();
                    }
                }
                if e.op != Op::Drop {
                    for a in &e.args {
                        if let Op::Call(to) = a.op {
                            wanted[to as usize] = true;
                        }
                    }
                }
            });
        }
        let mut removed: Vec<Vec<bool>> = given.iter().map(|g| vec![false; g.len()]).collect();
        let mut no_result = vec![false; given.len()];
        for (i, f) in self.funcs.iter_mut().enumerate() {
            let index = first + i;
            if self.exported[index] {
                continue;
            }
            let (gets, sets) = local_uses(f);
            for p in 0..f.params.len() {
                let constant = match &given[index][p] {
                    Given::One(op, ty) if sets[p] == 0 => Some((*op, *ty)),
                    _ => None,
                };
                removed[index][p] = !stuck[index][p] && (gets[p] == 0 || constant.is_some());
                if let (true, Some((op, ty))) = (removed[index][p], constant) {
                    f.body.each_mut(&mut |e| {
                        if e.op == Op::Get(p as u32) {
                            *e = Expr::new(op, ty, Vec::new());
                        }
                    });
                }
            }
            if removed[index].contains(&true) {
                remove_parameters(f, &removed[index]);
            }
            if f.result.is_value() && !wanted[index] {
                no_result[index] = true;
                give_nothing(f);
            }
        }
        for f in &mut self.funcs {
            f.body.each_mut(&mut |e| {
                let Op::Call(to) = e.op else { return };
                let gone = &removed[to as usize];
                if gone.contains(&true) {
                    let mut i = 0;
                    e.args.retain(|_| {
                        i += 1;
                        !gone[i - 1]
                    });
                }
                if no_result[to as usize] {
                    e.ty = Ty::None;
                }
            });
            // (`drop` of a call that gives nothing now.)
            f.body.each_mut(&mut |e| {
                if e.op == Op::Drop && e.args[0].ty == Ty::None {
                    *e = e.args.pop().unwrap();
                }
            });
        }
    }

    /// Puts functions that have one caller, and those no longer than a call, in the place of the call.
    pub fn inline(&mut self) -> bool {
        let first = self.first();
        let calls = self.calls();
        let sizes: Vec<usize> = self.funcs.iter().map(|f| size_of(&f.body)).collect();
        let good = |to: usize| {
            let Some(i) = to.checked_sub(first) else { return false };
            let calls_any = || self.funcs[i].body.any(&mut |e| matches!(e.op, Op::Call(_)));
            let args = self.funcs[i].params.len();
            if self.funcs[i].locals[args..].contains(&Ty::V128) {
                return false;
            }
            (calls[to] == 1 && !self.exported[to] && sizes[i] <= LARGEST_INLINED)
                || (sizes[i] <= 4 + 2 * args && !calls_any())
        };
        let candidates: Vec<bool> = (0..first + self.funcs.len()).map(good).collect();
        // A function that takes others in is not put elsewhere in the same round.
        let hosts: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.body.any(&mut |e| matches!(e.op, Op::Call(to) if candidates[to as usize])))
            .collect();
        let bodies: BTreeMap<u32, Func> = (0..self.funcs.len())
            .filter(|&i| candidates[first + i] && !hosts[i])
            .map(|i| ((first + i) as u32, self.funcs[i].clone()))
            .collect();
        if bodies.is_empty() {
            return false;
        }
        for (f, _) in self.funcs.iter_mut().zip(&hosts).filter(|h| *h.1) {
            let mut body = f.body.take();
            let mut grown = body.count_nodes();
            body.each_mut(&mut |e| {
                let Op::Call(to) = e.op else { return };
                let Some(callee) = bodies.get(&to) else { return };
                if grown > LARGEST_HOST {
                    return;
                }
                grown += callee.body.count_nodes();
                let args = std::mem::take(&mut e.args);
                *e = expand(f, callee, args);
            });
            f.body = body;
        }
        true
    }

    /// Removes functions nobody calls, makes one of those that are the same, and puts the ones
    /// with the most calls first. Gives the new index of each.
    pub fn arrange(&mut self) -> Vec<u32> {
        let first = self.first();
        let total = first + self.funcs.len();
        let mut same: Vec<u32> = (0..total as u32).collect();
        loop {
            let mut seen: BTreeMap<(Vec<Ty>, Ty, Vec<u8>), u32> = BTreeMap::new();
            let mut changed = false;
            for (i, f) in self.funcs.iter().enumerate() {
                let index = (first + i) as u32;
                if same[index as usize] != index {
                    continue;
                }
                let key = (f.params.clone(), f.result, write_body(f));
                let to = *seen.entry(key).or_insert(index);
                if to != index {
                    same[index as usize] = to;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            for i in 0..total {
                same[i] = same[same[i] as usize];
            }
            for f in &mut self.funcs {
                f.body.each_mut(&mut |e| {
                    if let Op::Call(to) = &mut e.op {
                        *to = same[*to as usize];
                    }
                });
            }
        }
        // What can be reached from outside.
        let mut live = vec![false; total];
        let mut work: Vec<usize> = (0..total).filter(|&i| self.exported[i]).map(|i| same[i] as usize).collect();
        while let Some(i) = work.pop() {
            if std::mem::replace(&mut live[i], true) || i < first {
                continue;
            }
            self.funcs[i - first].body.each(&mut |e| {
                if let Op::Call(to) = e.op {
                    work.push(to as usize);
                }
            });
        }
        let calls = self.calls();
        // The first 128 indices take one byte. Within both groups the order stays: functions that
        // are next to one another in the source are alike, and compress better that way.
        let alive = || (first..total).filter(|&i| live[i]);
        let mut popular: Vec<usize> = alive().collect();
        popular.sort_by_key(|&i| (std::cmp::Reverse(calls[i]), i));
        popular.truncate(128usize.saturating_sub(first));
        let order: Vec<usize> =
            alive().filter(|i| popular.contains(i)).chain(alive().filter(|i| !popular.contains(i))).collect();
        let mut number: Vec<u32> = (0..total as u32).collect();
        for (n, &i) in order.iter().enumerate() {
            number[i] = (first + n) as u32;
        }
        let mut old: Vec<Option<Func>> = std::mem::take(&mut self.funcs).into_iter().map(Some).collect();
        self.funcs = order.iter().map(|&i| old[i - first].take().unwrap()).collect();
        for f in &mut self.funcs {
            f.body.each_mut(&mut |e| {
                if let Op::Call(to) = &mut e.op {
                    *to = number[*to as usize];
                }
            });
        }
        same.iter().map(|&i| number[i as usize]).collect()
    }
}

/// A function larger than this (in bytes) stays one of its own even with a single caller, and a
/// caller of more nodes than `LARGEST_HOST` takes no more in: engines compile very large functions
/// slowly or not at all.
const LARGEST_INLINED: usize = 2000;
const LARGEST_HOST: usize = 12000;

/// The body of `callee` with `args` for its parameters, to stand in `f`.
fn expand(f: &mut Func, callee: &Func, args: Vec<Expr>) -> Expr {
    let base = f.locals.len() as u32;
    f.locals.extend_from_slice(&callee.locals);
    let labels = f.next_label;
    f.next_label += callee.next_label;
    let mut body = callee.body.clone();
    body.each_mut(&mut |e| match &mut e.op {
        Op::Get(l) | Op::Set(l) | Op::Tee(l) => *l += base,
        Op::Br(l) | Op::BrIf(l) | Op::Block(l) | Op::Loop(l) => *l += labels,
        _ => {}
    });
    let mut list: Vec<Expr> = args.into_iter().enumerate().map(|(i, a)| Expr::set(base + i as u32, a)).collect();
    // The other locals begin as 0, also when the call is in a loop.
    for (i, &ty) in callee.locals.iter().enumerate().skip(callee.params.len()) {
        let zero = match ty {
            Ty::I32 => Op::I32(0),
            Ty::I64 => Op::I64(0),
            Ty::F32 => Op::F32(0),
            Ty::F64 => Op::F64(0),
            _ => unreachable!("`inline` takes none with vectors"),
        };
        list.push(Expr::set(base + i as u32, Expr::new(zero, ty, Vec::new())));
    }
    body.ty = callee.result;
    list.push(body);
    let label = f.new_label();
    Expr::block(label, callee.result, list)
}

fn remove_parameters(f: &mut Func, gone: &[bool]) {
    // A parameter that is gone becomes a local.
    let n = f.params.len();
    let mut number = vec![0u32; f.locals.len()];
    let mut locals = Vec::with_capacity(f.locals.len());
    for pass in [false, true] {
        for (l, g) in gone.iter().enumerate() {
            if *g == pass {
                number[l] = locals.len() as u32;
                locals.push(f.locals[l]);
            }
        }
    }
    for (l, number) in number.iter_mut().enumerate().skip(n) {
        *number = l as u32;
        locals.push(f.locals[l]);
    }
    f.locals = locals;
    let mut i = 0;
    f.params.retain(|_| {
        i += 1;
        !gone[i - 1]
    });
    f.body.each_mut(&mut |e| {
        if let Op::Get(l) | Op::Set(l) | Op::Tee(l) = &mut e.op {
            *l = number[*l as usize];
        }
    });
}

/// Drops what `f` returns.
fn give_nothing(f: &mut Func) {
    let mut next = f.next_label;
    f.body.each_mut(&mut |e| {
        if e.op == Op::Br(FUNCTION) {
            if let Some(v) = e.args.pop() {
                *e = Expr::block(next, Ty::Never, vec![Expr::drop(v), Expr::br(FUNCTION)]);
                next += 1;
            }
        }
    });
    f.next_label = next;
    f.result = Ty::None;
    if let Some(last) = f.body.args.last_mut().filter(|v| v.ty.is_value()) {
        *last = Expr::drop(last.take());
    }
    f.body.ty = Ty::None;
}
