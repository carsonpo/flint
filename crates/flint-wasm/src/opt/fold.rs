//! Writes the same statements once where several ways end in them.
//!
//! A tail is the end of a list of statements that does not go on: it ends in a branch, a return or
//! a trap. When lists in a block have a tail in common, the block becomes
//!
//! ```text
//! block $outer { block $shared { ..; br $shared; ..; br $shared } tail }
//! ```
//!
//! The checks of a program are the smallest case: `if (!ok) { unreachable }` in several places
//! becomes `br_if $shared (!ok)` in each, and one `unreachable`.

use super::ir::*;
use super::write::size_of;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Tails longer than this are not looked for.
const LONGEST: usize = 24;

pub fn fold_tails(f: &mut Func) {
    for _ in 0..12 {
        let uses = label_uses(f);
        let mut implicit = Vec::new();
        end_in_branch(&mut f.body, &uses, &mut implicit);
        let mut c = Collector { implicit: &implicit, ..Default::default() };
        c.visit(&f.body, false);
        let mut merges = choose(&c);
        let done = merges.is_empty();
        for m in &mut merges {
            m.shared = f.new_label();
        }
        Apply { merges, next_list: 0 }.visit(&mut f.body);
        super::clean::clean(f);
        if done {
            return;
        }
    }
}

/// Writes out the branch at the end of each block somebody branches to (and a return at the end of
/// the function), so that the end is a tail like any other. `clean` removes them again.
fn end_in_branch(e: &mut Expr, uses: &[u32], implicit: &mut Vec<Label>) {
    for a in &mut e.args {
        end_in_branch(a, uses, implicit);
    }
    if let Op::Block(l) = e.op {
        if l == FUNCTION || uses[l as usize] > 0 {
            branch_at_end(&mut e.args, l, uses);
            implicit.push(l);
        }
    }
}

fn branch_at_end(list: &mut Vec<Expr>, l: Label, uses: &[u32]) {
    match list.last_mut() {
        Some(last) if last.ty == Ty::Never => return,
        Some(last) if last.ty.is_value() => {
            let v = list.pop().unwrap();
            return list.push(Expr::new(Op::Br(l), Ty::Never, vec![v]));
        }
        Some(last) if last.op == Op::If => {
            for arm in &mut last.args[1..] {
                if !matches!(arm.op, Op::Block(k) if uses.get(k as usize).is_some_and(|&n| n > 0)) {
                    branch_at_end(&mut arm.args, l, uses);
                }
            }
        }
        _ => {}
    }
    list.push(Expr::br(l));
}

/// A list of statements that ends in a branch or a trap.
struct Ending {
    list: u32,
    /// From the last statement back: its hash, its size, and the lists inside it.
    statements: Vec<(u64, usize)>,
    /// The number of the first list inside each of these statements. (Lists are numbered from the
    /// inside out.)
    inner: Vec<u32>,
    /// The list is all of the only arm of an `if`, which a `br_if` can replace.
    sole_arm: bool,
    /// The branch at its end was put there by `end_in_branch`, perhaps.
    implicit: bool,
    /// For a tail of so many statements, the label of the block it can go into: the innermost one
    /// it refers to.
    scopes: Vec<Label>,
}

#[derive(Default)]
struct Collector<'a> {
    implicit: &'a [Label],
    endings: Vec<Ending>,
    next_list: u32,
    /// The labels around the place of the walk, and the loops that control can fall out of.
    around: Vec<Label>,
    leaky: Vec<Label>,
}

impl Collector<'_> {
    fn visit(&mut self, e: &Expr, sole_arm: bool) {
        let (Op::Block(l) | Op::Loop(l)) = e.op else {
            for (i, a) in e.args.iter().enumerate() {
                self.visit(a, e.op == Op::If && i == 1 && e.args.len() == 2);
            }
            return;
        };
        self.around.push(l);
        if matches!(e.op, Op::Loop(_)) && e.args.last().is_none_or(|s| s.ty != Ty::Never) {
            self.leaky.push(l);
        }
        let mut firsts = Vec::with_capacity(e.args.len());
        for a in &e.args {
            firsts.push(self.next_list);
            self.visit(a, false);
        }
        let list = self.next_list;
        self.next_list += 1;
        if let Some(Expr { op: last @ (Op::Br(_) | Op::Unreachable), .. }) = e.args.last() {
            let mut end = Ending {
                list,
                statements: Vec::new(),
                inner: Vec::new(),
                sole_arm,
                implicit: matches!(last, Op::Br(t) if self.implicit.contains(t)),
                scopes: Vec::new(),
            };
            let mut scope = 0;
            for (s, &first) in e.args.iter().zip(&firsts).rev().take(LONGEST) {
                let mut h = DefaultHasher::new();
                let mut free = Vec::new();
                hash(s, &mut Vec::new(), &mut free, &mut h);
                end.statements.push((h.finish(), size_of(s)));
                end.inner.push(first);
                for l in free {
                    scope = scope.max(self.around.iter().rposition(|&a| a == l).unwrap_or(0));
                }
                end.scopes.push(self.around[scope]);
            }
            self.endings.push(end);
        }
        self.around.pop();
    }
}

/// Hashes `e`; labels of its own by their depth, others by their number, which go to `free`.
fn hash(e: &Expr, own: &mut Vec<Label>, free: &mut Vec<Label>, h: &mut DefaultHasher) {
    std::mem::discriminant(&e.op).hash(h);
    match e.op {
        Op::Br(l) | Op::BrIf(l) => match own.iter().rposition(|&o| o == l) {
            Some(depth) => depth.hash(h),
            None => {
                (l, "outer").hash(h);
                free.push(l);
            }
        },
        Op::Block(_) | Op::Loop(_) | Op::If => {}
        op => op.hash(h),
    }
    let label = if let Op::Block(l) | Op::Loop(l) = e.op { Some(l) } else { None };
    own.extend(label);
    e.args.len().hash(h);
    for a in &e.args {
        hash(a, own, free, h);
    }
    own.truncate(own.len() - usize::from(label.is_some()));
}

/// Lists that end in the same `length` statements.
struct Merge {
    lists: Vec<u32>,
    length: usize,
    scope: Label,
    saved: i64,
    /// The new block, and the statements that go after it once they are found.
    shared: Label,
    tail: Option<Vec<Expr>>,
}

fn choose(c: &Collector) -> Vec<Merge> {
    let mut found: Vec<Merge> = Vec::new();
    // Groups of endings with the same last n statements, for n = 1, 2, ..
    let mut groups: Vec<Vec<usize>> = vec![(0..c.endings.len()).collect()];
    for n in 1..=LONGEST {
        let mut next: Vec<Vec<usize>> = Vec::new();
        for g in &groups {
            let mut by_hash: HashMap<u64, Vec<usize>> = HashMap::new();
            let mut order = Vec::new();
            for &i in g {
                if let Some(s) = c.endings[i].statements.get(n - 1) {
                    by_hash.entry(s.0).or_insert_with(|| {
                        order.push(s.0);
                        Vec::new()
                    });
                    by_hash.get_mut(&s.0).unwrap().push(i);
                }
            }
            next.extend(order.into_iter().map(|h| by_hash.remove(&h).unwrap()).filter(|g| g.len() > 1));
        }
        for g in &next {
            found.extend(merge_of(c, g, n));
        }
        groups = next;
        if groups.is_empty() {
            break;
        }
    }
    found.sort_by_key(|m| (-m.saved, m.lists[0], m.length));
    // Those that can be done together: no list twice, and none inside a tail that moves.
    let mut taken: Vec<(u32, u32)> = Vec::new();
    let mut chosen = Vec::new();
    for m in found {
        let ranges: Vec<(u32, u32)> = m
            .lists
            .iter()
            .map(|&l| {
                let e = c.endings.iter().find(|e| e.list == l).unwrap();
                (e.inner[m.length - 1], l)
            })
            .collect();
        if ranges.iter().all(|r| taken.iter().all(|t| r.1 < t.0 || t.1 < r.0)) {
            taken.extend(ranges);
            chosen.push(m);
        }
    }
    chosen
}

fn merge_of(c: &Collector, group: &[usize], n: usize) -> Option<Merge> {
    let first = &c.endings[group[0]];
    let scope = first.scopes[n - 1];
    if c.leaky.contains(&scope) || group.iter().any(|&i| c.endings[i].scopes[n - 1] != scope) {
        return None;
    }
    let size: usize = first.statements[..n].iter().map(|s| s.1).sum();
    let last = first.statements[0].1;
    let (mut before, mut after) = (0, 3 + size);
    for &i in group {
        let e = &c.endings[i];
        let sole = e.sole_arm && e.statements.len() == n;
        before += size + if sole { 3 } else { 0 } - if e.implicit { last } else { 0 };
        after += if e.implicit { 0 } else { 2 };
    }
    let saved = before as i64 - after as i64;
    let lists = group.iter().map(|&i| c.endings[i].list).collect();
    (saved > 0).then_some(Merge { lists, length: n, scope, saved, shared: 0, tail: None })
}

struct Apply {
    merges: Vec<Merge>,
    next_list: u32,
}

impl Apply {
    fn visit(&mut self, e: &mut Expr) {
        for a in &mut e.args {
            self.visit(a);
        }
        let (Op::Block(l) | Op::Loop(l)) = e.op else { return };
        for m in &mut self.merges {
            if m.lists.contains(&self.next_list) {
                let tail = e.args.split_off(e.args.len() - m.length);
                m.tail.get_or_insert(tail);
                e.args.push(Expr::br(m.shared));
            }
        }
        self.next_list += 1;
        for m in &mut self.merges {
            if l == m.scope {
                let body = std::mem::take(&mut e.args);
                e.args.push(Expr::block(m.shared, Ty::None, body));
                e.args.extend(m.tail.take().expect("the tail is inside the block"));
            }
        }
    }
}
