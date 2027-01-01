//! Computes an expression once if it stands in several places and nothing it reads changes in
//! between: the first one goes into a local (`local.tee`), the others read it.

use super::effects::{self, Effects};
use super::ir::*;
use super::write::size_of;
use std::collections::HashMap;

/// An expression needs this many bytes: a `tee` and a `get` take two each.
const SHORTEST: usize = 5;

pub fn reuse(f: &mut Func) {
    let mut facts = Vec::new();
    collect(&f.body, &mut facts);
    let mut r = Reuse {
        facts: &facts,
        next: 0,
        entries: Vec::new(),
        locals: f.locals.clone(),
        tees: HashMap::new(),
        gets: HashMap::new(),
    };
    r.visit(&f.body);
    let (tees, gets, locals) = (r.tees, r.gets, r.locals);
    f.locals = locals;
    if !gets.is_empty() {
        apply(&mut f.body, &mut 0, &tees, &gets);
    }
}

/// What the pass needs of a node, all of them in the order of a walk from the root.
struct Fact {
    nodes: usize,
    /// For an expression that can be reused: its size and effects.
    candidate: Option<(usize, Effects)>,
}

fn collect(e: &Expr, out: &mut Vec<Fact>) {
    let at = out.len();
    out.push(Fact { nodes: 0, candidate: None });
    for a in &e.args {
        collect(a, out);
    }
    out[at].nodes = out.len() - at;
    let simple = matches!(e.op, Op::Num(_) | Op::Load { .. } | Op::Select | Op::SimdLoad { .. } | Op::Simd(_));
    if e.ty.is_value() && simple && out[at].nodes < 64 {
        let size = size_of(e);
        if size >= SHORTEST {
            let fx = Effects::of(e);
            if fx.is_pure() {
                out[at].candidate = Some((size, fx));
            }
        }
    }
}

/// An expression that has been computed, and still has the same value.
struct Entry<'a> {
    e: &'a Expr,
    fx: &'a Effects,
    at: usize,
    /// The local that holds it, if one does.
    held: Option<u32>,
}

struct Reuse<'a> {
    facts: &'a [Fact],
    next: usize,
    entries: Vec<Entry<'a>>,
    locals: Vec<Ty>,
    /// By the number of the node: the local it is written to, or replaced by.
    tees: HashMap<usize, u32>,
    gets: HashMap<usize, u32>,
}

impl<'a> Reuse<'a> {
    fn visit(&mut self, e: &'a Expr) {
        let at = self.next;
        let facts = self.facts;
        self.next += 1;
        if facts[at].candidate.is_some() {
            if let Some(entry) = self.entries.iter_mut().find(|x| x.e == e) {
                let local = entry.held.unwrap_or_else(|| {
                    self.locals.push(e.ty);
                    let l = self.locals.len() as u32 - 1;
                    self.tees.insert(entry.at, l);
                    l
                });
                entry.held = Some(local);
                self.gets.insert(at, local);
                self.next = at + facts[at].nodes;
                return;
            }
        }
        match e.op {
            Op::If => {
                self.visit(&e.args[0]);
                for arm in &e.args[1..] {
                    let first = self.next;
                    self.visit(arm);
                    self.leave(first);
                }
            }
            Op::Loop(_) => {
                let fx = Effects::of(e);
                self.entries.retain(|x| !x.fx.conflicts_with(&fx) && x.held.is_none_or(|l| !fx.writes.contains(&l)));
                self.list(e);
            }
            Op::Block(l) => {
                let first = self.next;
                self.list(e);
                if e.targets(l) {
                    self.leave(first);
                }
            }
            _ => self.list(e),
        }
        let flags = effects::flags_of_node(e) & !(effects::BRANCH | effects::LOOP);
        if flags != 0 {
            self.entries.retain(|x| !x.fx.conflicts(flags));
        }
        if let Op::Set(l) | Op::Tee(l) = e.op {
            self.entries.retain(|x| !x.fx.reads.contains(&l));
            for x in &mut self.entries {
                if x.held == Some(l) {
                    x.held = None;
                    // (Its first place can write only one new local; it has none yet.)
                }
                if x.at == at + 1 && x.held.is_none() {
                    x.held = Some(l);
                }
            }
        }
        if let Some((_, fx)) = &facts[at].candidate {
            self.entries.push(Entry { e, fx, at, held: None });
        }
    }

    fn list(&mut self, e: &'a Expr) {
        for a in &e.args {
            self.visit(a);
        }
    }

    /// Forgets what was computed from node `first` on: control may not have been there.
    fn leave(&mut self, first: usize) {
        self.entries.retain(|x| x.at < first);
    }
}

fn apply(e: &mut Expr, next: &mut usize, tees: &HashMap<usize, u32>, gets: &HashMap<usize, u32>) {
    let at = *next;
    *next += 1;
    if let Some(&l) = gets.get(&at) {
        *next += e.count_nodes() - 1;
        *e = Expr::get(l, e.ty);
        return;
    }
    for a in &mut e.args {
        apply(a, next, tees, gets);
    }
    if let Some(&l) = tees.get(&at) {
        let ty = e.ty;
        *e = Expr::new(Op::Tee(l), ty, vec![e.take()]);
    }
}
