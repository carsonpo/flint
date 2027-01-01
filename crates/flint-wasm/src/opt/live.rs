//! Which locals are still to be read, at each place of a function; and from that, writes that
//! nobody reads, and locals that can share a place.

use super::ir::*;

/// A set of locals.
#[derive(Clone, PartialEq, Default)]
struct Set(Vec<u64>);

impl Set {
    fn new(n: usize) -> Set {
        Set(vec![0; n.div_ceil(64)])
    }
    fn has(&self, l: u32) -> bool {
        self.0[l as usize / 64] & (1 << (l % 64)) != 0
    }
    fn add(&mut self, l: u32) {
        self.0[l as usize / 64] |= 1 << (l % 64);
    }
    fn remove(&mut self, l: u32) {
        self.0[l as usize / 64] &= !(1 << (l % 64));
    }
    fn join(&mut self, other: &Set) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a |= b;
        }
    }
    fn each(&self, mut f: impl FnMut(u32)) {
        for (i, &w) in self.0.iter().enumerate() {
            let mut w = w;
            while w != 0 {
                f(i as u32 * 64 + w.trailing_zeros());
                w &= w - 1;
            }
        }
    }
}

/// What a walk does at each write of a local, given the locals that are live after it. It may
/// replace the write.
trait Visitor {
    fn write(&mut self, e: &mut Expr, live: &Set);
}

/// A walk against the order of execution.
struct Walk<'a, V> {
    live: Set,
    /// What is live at the place of each label; for a loop, as far as is known.
    at: Vec<Set>,
    visitor: &'a mut V,
    /// Whether the walk is the last over this part, with everything known.
    settled: bool,
}

fn walk<V: Visitor>(f: &mut Func, visitor: &mut V) -> Set {
    let n = f.locals.len();
    let mut w = Walk {
        live: Set::new(n),
        at: vec![Set::new(n); f.next_label as usize],
        visitor,
        settled: true,
    };
    w.expr(&mut f.body);
    w.live
}

impl<V: Visitor> Walk<'_, V> {
    fn list(&mut self, list: &mut [Expr]) {
        for e in list.iter_mut().rev() {
            self.expr(e);
        }
    }

    fn expr(&mut self, e: &mut Expr) {
        match e.op {
            Op::Br(l) => {
                self.live.clone_from(&self.at[l as usize]);
            }
            Op::BrIf(l) => self.live.join(&self.at[l as usize]),
            Op::Unreachable => self.live.0.fill(0),
            Op::Get(l) => self.live.add(l),
            Op::Set(l) | Op::Tee(l) => {
                if self.settled {
                    let op = e.op;
                    self.visitor.write(e, &self.live);
                    if e.op != op {
                        return self.expr(e);
                    }
                }
                self.live.remove(l);
            }
            Op::Block(l) => self.at[l as usize].clone_from(&self.live),
            Op::Loop(l) => {
                let (after, settled) = (self.live.clone(), self.settled);
                self.settled = false;
                loop {
                    self.live.clone_from(&after);
                    self.list(&mut e.args);
                    let mut start = self.live.clone();
                    start.join(&self.at[l as usize]);
                    if start == self.at[l as usize] {
                        break;
                    }
                    self.at[l as usize] = start;
                }
                self.settled = settled;
                if settled {
                    self.live = after;
                    self.list(&mut e.args);
                }
                return;
            }
            Op::If => {
                let after = self.live.clone();
                if let [_, arms @ ..] = &mut e.args[..] {
                    let mut joined = if arms.len() == 1 { after.clone() } else { Set::new(0) };
                    for arm in arms {
                        self.live.clone_from(&after);
                        self.expr(arm);
                        if joined.0.is_empty() {
                            joined = self.live.clone();
                        } else {
                            joined.join(&self.live);
                        }
                    }
                    self.live = joined;
                }
                return self.expr(&mut e.args[0]);
            }
            _ => {}
        }
        self.list(&mut e.args);
    }
}

struct Dead;

impl Visitor for Dead {
    fn write(&mut self, e: &mut Expr, live: &Set) {
        let (Op::Set(l) | Op::Tee(l)) = e.op else { return };
        if !live.has(l) {
            *e = if e.op == Op::Tee(l) { e.args.pop().unwrap() } else { Expr::drop(e.args.pop().unwrap()) };
        }
    }
}

/// Takes out every write of a local that is not read afterwards.
pub fn remove_dead_writes(f: &mut Func) {
    walk(f, &mut Dead);
}

/// Which locals may not share a place.
struct Interference {
    /// Words in a row of `clash`, a bit for each other local.
    words: usize,
    clash: Vec<u64>,
    tys: Vec<Ty>,
    /// `a = b`: these had better share one. Counted.
    copies: std::collections::BTreeMap<(u32, u32), u32>,
}

impl Interference {
    fn add(&mut self, a: u32, b: u32) {
        for (a, b) in [(a as usize, b as usize), (b as usize, a as usize)] {
            self.clash[a * self.words + b / 64] |= 1 << (b % 64);
        }
    }
    fn has(&self, a: u32, b: u32) -> bool {
        self.clash[a as usize * self.words + b as usize / 64] & (1 << (b % 64)) != 0
    }
}

/// The locals whose value `e` may hand on unchanged.
fn sources(e: &Expr, out: &mut Vec<u32>) {
    match e.op {
        Op::Get(l) | Op::Tee(l) => out.push(l),
        Op::If if e.args.len() == 3 => {
            sources(&e.args[1], out);
            sources(&e.args[2], out);
        }
        Op::Select => {
            sources(&e.args[0], out);
            sources(&e.args[1], out);
        }
        Op::Block(_) => {
            if let Some(last) = e.args.last() {
                sources(last, out);
            }
        }
        _ => {}
    }
}

impl Visitor for Interference {
    fn write(&mut self, e: &mut Expr, live: &Set) {
        let (Op::Set(x) | Op::Tee(x)) = e.op else { return };
        let v = &e.args[0];
        // After `x = y` both hold the same.
        let same = if let Op::Get(y) | Op::Tee(y) = v.op { Some(y) } else { None };
        live.each(|y| {
            if y != x && Some(y) != same && self.tys[x as usize] == self.tys[y as usize] {
                self.add(x, y);
            }
        });
        let mut from = Vec::new();
        sources(v, &mut from);
        for y in from {
            if y != x {
                *self.copies.entry((x.min(y), x.max(y))).or_default() += 1;
            }
        }
    }
}

/// Lets locals share a place when one is not needed while the other is, first of all those that
/// are copied to one another; then numbers them, the most used first.
pub fn share_locals(f: &mut Func) {
    let n = f.locals.len();
    let params = f.params.len();
    let words = n.div_ceil(64);
    let mut graph = Interference {
        words,
        clash: vec![0; words * n],
        tys: f.locals.clone(),
        copies: Default::default(),
    };
    let at_entry = walk(f, &mut graph);
    // At the start the parameters have their values, and the locals read before they are written are 0.
    let mut first: Vec<u32> = (0..params as u32).collect();
    at_entry.each(|l| {
        if l as usize >= params {
            first.push(l);
        }
    });
    for (i, &a) in first.iter().enumerate() {
        for &b in &first[i + 1..] {
            if graph.tys[a as usize] == graph.tys[b as usize] {
                graph.add(a, b);
            }
        }
    }
    let (gets, sets) = local_uses(f);
    let weight = |l: usize| gets[l] + sets[l];

    // Join the two sides of copies, the most frequent first.
    let mut group: Vec<u32> = (0..n as u32).collect();
    let mut members: Vec<Vec<u32>> = (0..n as u32).map(|l| vec![l]).collect();
    let mut copies: Vec<((u32, u32), u32)> = graph.copies.iter().map(|(&p, &c)| (p, c)).collect();
    copies.sort_by_key(|&(pair, count)| (std::cmp::Reverse(count), pair));
    let fits = |graph: &Interference, a: &[u32], b: &[u32]| a.iter().all(|&x| b.iter().all(|&y| !graph.has(x, y)));
    for ((a, b), _) in copies {
        let (a, b) = (group[a as usize], group[b as usize]);
        if a == b || f.locals[a as usize] != f.locals[b as usize] || (a as usize) < params && (b as usize) < params {
            continue;
        }
        if fits(&graph, &members[a as usize], &members[b as usize]) {
            let (into, from) = (a.min(b), a.max(b));
            let moved = std::mem::take(&mut members[from as usize]);
            for &l in &moved {
                group[l as usize] = into;
            }
            members[into as usize].extend(moved);
        }
    }
    // Then put each group into the first place that has room, the heaviest first.
    let mut order: Vec<u32> = (params as u32..n as u32)
        .filter(|&l| !members[l as usize].is_empty() && members[l as usize].iter().any(|&m| weight(m as usize) > 0))
        .collect();
    let group_weight = |l: u32| members[l as usize].iter().map(|&m| weight(m as usize)).sum::<u32>();
    order.sort_by_key(|&l| (std::cmp::Reverse(group_weight(l)), l));
    let mut places: Vec<(Ty, Vec<u32>, u32)> =
        (0..params).map(|p| (f.locals[p], members[p].clone(), u32::MAX)).collect();
    let mut place_of = vec![u32::MAX; n];
    for (p, place) in places.iter().enumerate() {
        for &m in &place.1 {
            place_of[m as usize] = p as u32;
        }
    }
    for l in order {
        let group = &members[l as usize];
        let ty = f.locals[l as usize];
        let at = places.iter().position(|(t, held, _)| *t == ty && fits(&graph, held, group)).unwrap_or_else(|| {
            places.push((ty, Vec::new(), 0));
            places.len() - 1
        });
        places[at].1.extend_from_slice(group);
        places[at].2 = places[at].2.saturating_add(group_weight(l));
        for &m in group {
            place_of[m as usize] = at as u32;
        }
    }
    // One run of each type; the types and the places in them by weight.
    let mut by_type: std::collections::BTreeMap<Ty, u32> = Default::default();
    for (ty, _, w) in &places[params..] {
        *by_type.entry(*ty).or_default() += w;
    }
    let mut numbered: Vec<usize> = (params..places.len()).collect();
    numbered.sort_by_key(|&i| {
        let (ty, _, w) = &places[i];
        (std::cmp::Reverse(by_type[ty]), *ty, std::cmp::Reverse(*w), i)
    });
    let mut number = vec![0u32; places.len()];
    for (i, p) in (0..params).chain(numbered.iter().copied()).enumerate() {
        number[p] = i as u32;
    }
    f.locals.truncate(params);
    f.locals.extend(numbered.iter().map(|&i| places[i].0));
    f.body.each_mut(&mut |e| {
        if let Op::Get(l) | Op::Set(l) | Op::Tee(l) = &mut e.op {
            *l = number[place_of[*l as usize] as usize];
        }
        match e.op {
            Op::Set(l) if e.args[0].op == Op::Get(l) => *e = Expr::nop(),
            Op::Tee(l) if e.args[0].op == Op::Get(l) => *e = e.args.pop().unwrap(),
            _ => {}
        }
    });
}
