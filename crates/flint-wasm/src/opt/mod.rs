//! The size optimizer of `-Os` and `-Oz`.
//!
//! The emitter (`enc.rs`) writes each SSA value into a local of its own. Here those bodies are read
//! into trees (`read`), rewritten, and written again (`write`):
//!
//! - `sink` puts values where they are read, and replaces copies and constants;
//! - `lift` gives `if`s and blocks values;
//! - `peephole` shortens expressions, with what `bits` knows of the size of values;
//! - `narrow` puts 64-bit values into 32-bit locals, parameters and results;
//! - `reuse` computes an expression once that stands in several places;
//! - `live` removes writes that nobody reads and lets locals share places;
//! - `fold` writes the same statements once where several ways end in them;
//! - `module` does what concerns functions as a whole: unused parameters, inlining, duplicates;
//! - `words` turns struct copies into calls;
//! - `clean` removes what the others leave behind.

mod bits;
mod clean;
mod effects;
mod fold;
mod ir;
mod lift;
mod live;
mod module;
mod narrow;
#[cfg(test)]
mod pass_tests;
mod peephole;
#[cfg(test)]
mod random_tests;
mod read;
mod reuse;
mod sink;
mod words;
mod write;

use bits::Known;
use ir::{check, Func, Ty};
use module::Program;
use read::Signature;

/// The functions of a module, as the emitter has them.
pub struct Module<'a> {
    /// Parameter and result types.
    pub types: &'a [(Vec<u8>, Vec<u8>)],
    /// The type of each function: first the imported ones, then those with a body.
    pub functions: Vec<u32>,
    pub bodies: Vec<Vec<u8>>,
    /// The functions that can be called from outside.
    pub exports: Vec<u32>,
}

/// What `Module::optimize` makes of them.
pub struct Optimized {
    pub types: Vec<(Vec<u8>, Vec<u8>)>,
    /// The type of each function, as in `Module`.
    pub functions: Vec<u32>,
    pub bodies: Vec<Vec<u8>>,
    /// The new index of each function.
    pub index: Vec<u32>,
}

impl Module<'_> {
    fn signatures(&self) -> Result<Vec<Signature>, String> {
        let side = |bytes: &[u8]| bytes.iter().map(|&b| Ty::from_byte(b)).collect::<Result<Vec<_>, _>>();
        let all: Vec<Signature> = self
            .types
            .iter()
            .map(|(p, r)| Ok((side(p)?, side(r)?.first().copied().unwrap_or(Ty::None))))
            .collect::<Result<_, String>>()?;
        Ok(self.functions.iter().map(|&t| all[t as usize].clone()).collect())
    }

    /// Makes the module smaller.
    pub fn optimize(&self) -> Result<Optimized, String> {
        let mut sigs = self.signatures()?;
        let first = self.functions.len() - self.bodies.len();
        let mut funcs: Vec<Func> = Vec::with_capacity(self.bodies.len());
        for (i, body) in self.bodies.iter().enumerate() {
            funcs.push(read::read_body(body, &sigs[first + i], &sigs)?);
            check(&funcs[i], "read_body");
        }
        sigs.truncate(first);
        let mut exported = vec![false; self.functions.len()];
        exported[..first].fill(true);
        for &e in &self.exports {
            exported[e as usize] = true;
        }
        let mut p = Program { imports: sigs, funcs, exported };
        run(&mut p);
        let index = p.arrange();
        Ok(assemble(&p, index))
    }
}

/// The order of the passes.
fn run(p: &mut Program) {
    let first = p.imports.len();
    let mut known = Known::default();
    in_parallel(&mut p.funcs, &|i, f| {
        clean::clean(f);
        check(f, "clean");
        for _ in 0..3 {
            round(f, first + i, &known);
        }
    });
    known.results = vec![64; p.exported.len()];
    for turn in 0..3 {
        if turn > 0 {
            p.inline();
            p.funcs.iter().for_each(|f| check(f, "inline"));
        }
        p.remove_unused_parameters();
        known.params.clear(); // (Parameters have other numbers now.)
        for _ in 0..2 {
            known = narrow::learn(&p.funcs, first, &p.exported, &known);
        }
        narrow::narrow_signatures(&mut p.funcs, first, &p.exported, &known);
        in_parallel(&mut p.funcs, &|i, f| {
            check(f, "parameters");
            clean::clean(f);
            check(f, "clean");
            round(f, first + i, &known);
            narrow::narrow_locals(f, first + i, &known);
            round(f, first + i, &known);
        });
    }
    words::outline_copies(p);
    in_parallel(&mut p.funcs, &|i, f| {
        check(f, "outline_copies");
        reuse::reuse(f);
        check(f, "reuse");
        round(f, first + i, &known);
        finish(f, first + i, &known);
    });
}

/// One turn of the passes that help each other.
fn round(f: &mut Func, index: usize, known: &Known) {
    sink::sink(f);
    check(f, "sink");
    clean::clean(f);
    check(f, "clean");
    peephole::peephole(f, index, known);
    check(f, "peephole");
    lift::lift(f);
    check(f, "lift");
    live::remove_dead_writes(f);
    check(f, "remove_dead_writes");
    clean::clean(f);
    check(f, "clean");
}

/// The passes after which a function is harder to read: shared locals and shared tails.
fn finish(f: &mut Func, index: usize, known: &Known) {
    for _ in 0..2 {
        live::share_locals(f);
        fold::fold_tails(f);
        check(f, "fold_tails");
        round(f, index, known);
        round(f, index, known);
    }
    live::share_locals(f);
    lift::lower_kept_values(f);
    check(f, "lower_kept_values");
    fold::fold_tails(f);
    check(f, "fold_tails");
    clean::clean(f);
}

/// Writes the functions; the types are the ones in use, the most used first.
fn assemble(p: &Program, index: Vec<u32>) -> Optimized {
    let sigs = p.imports.iter().map(|(p, r)| (p.as_slice(), *r));
    let sigs: Vec<(&[Ty], Ty)> = sigs.chain(p.funcs.iter().map(|f| (f.params.as_slice(), f.result))).collect();
    let mut uses: std::collections::BTreeMap<(&[Ty], Ty), usize> = Default::default();
    for s in &sigs {
        *uses.entry(*s).or_default() += 1;
    }
    let mut order: Vec<((&[Ty], Ty), usize)> = uses.into_iter().collect();
    order.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let number = |s: &(&[Ty], Ty)| order.iter().position(|o| o.0 == *s).unwrap() as u32;
    let bytes = |tys: &[Ty]| tys.iter().filter(|t| t.is_value()).map(|t| t.byte()).collect::<Vec<u8>>();
    Optimized {
        types: order.iter().map(|((p, r), _)| (bytes(p), bytes(&[*r]))).collect(),
        functions: sigs.iter().map(number).collect(),
        bodies: p.funcs.iter().map(write::write_body).collect(),
        index,
    }
}

/// Runs `work` on each function, on a few threads (with a stack for deep trees).
fn in_parallel(funcs: &mut [Func], work: &(dyn Fn(usize, &mut Func) + Sync)) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
    let queue = std::sync::Mutex::new(funcs.iter_mut().enumerate());
    std::thread::scope(|s| {
        for _ in 0..threads {
            let run = || {
                loop {
                    let next = queue.lock().unwrap().next();
                    let Some((i, f)) = next else { return };
                    work(i, f);
                }
            };
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(s, run).expect("a thread");
        }
    });
}
