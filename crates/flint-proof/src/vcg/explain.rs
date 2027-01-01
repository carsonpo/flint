//! What to say when a proof fails: the part of the contract that is not proved, and a small example.
//!
//! This runs only after a failure. It cannot make a proof pass: the caller returns an error in each
//! case.

use super::VcgContext;
use super::spec::augment_hyps_with_recursive_spec_axioms;
use super::types::{EnumSchema, PayTy, enum_payload_var, enum_tag_var};
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use crate::{omega, omega_trace};
use flint_core::{Diag, Span};
use flint_syntax::{BinOp, Expr, ExprKind};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

/// `MARK == k` in front of a condition connects it to entry `k` of the list of marks. No other
/// formula contains this name, so the extra fact has no effect on a proof.
const MARK: &str = "__mark";
/// This text is in each message of this module.
const EXPLAINED: &str = " failed: cannot prove ";
const FIND_TIME: Duration = Duration::from_millis(1500);
const EXAMPLE_TIME: Duration = Duration::from_millis(1000);
const MAX_RANGE: i128 = 40;
/// An example with more values than this does not help.
const MAX_VALUES: usize = 200;
const STACK: usize = 512 << 20;

thread_local! {
    /// The number of proofs in this item, and the proof that failed.
    static PROOFS: Cell<(usize, Option<usize>)> = const { Cell::new((0, None)) };
    static TIME_LIMIT: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// Start the first look at an item.
pub(crate) fn start_item() {
    PROOFS.set((0, None));
}

/// Look again at an item with a proof that failed. `run` skips the proofs before that one, so its
/// result is not a proof. This returns only an error, or nothing. A large condition needs a large
/// stack, thus this uses a new thread.
pub(crate) fn second_look<T>(run: impl FnOnce() -> Result<T, Diag> + Send) -> Option<Diag> {
    let count = PROOFS.get().0;
    let look = || {
        PROOFS.set((0, Some(count)));
        run().err().filter(|d| d.message.contains(EXPLAINED))
    };
    std::thread::scope(|s| std::thread::Builder::new().stack_size(STACK).spawn_scoped(s, look).ok()?.join().ok()?)
}

/// The next proof starts. In the second look, the proofs before the one that failed pass, and the
/// one that failed fails at once.
pub(super) fn next_proof() -> Option<bool> {
    PROOFS.with(|p| {
        let (n, failed) = p.get();
        p.set((n + 1, failed));
        failed.map(|k| n + 1 < k)
    })
}

/// The search for a proof is too long. Only the second look at a failure has a limit in time.
pub(crate) fn out_of_time() -> bool {
    TIME_LIMIT.get().is_some_and(|end| Instant::now() > end)
}

fn with_limit<T>(end: Instant, f: impl FnOnce() -> T) -> T {
    TIME_LIMIT.set(Some(end));
    let out = f();
    TIME_LIMIT.set(None);
    out
}

/// What a condition is for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Why {
    Ensures,
    InvariantStart,
    InvariantTurn,
    Requires(Span),
    Assert,
    Decreases,
    CallDecreases(Span),
    Safe,
}

pub(super) struct Mark {
    why: Why,
    expr: Span,
    what: &'static str,
}

pub(super) type Marks = Option<RefCell<Vec<Mark>>>;

fn mark_of(f: &Formula) -> Option<usize> {
    match f {
        Formula::Eq(Term::Var(n), Term::Int(k)) if n == MARK => k.to_usize(),
        _ => None,
    }
}

/// Remove the marks.
pub(super) fn strip(f: &Formula) -> Formula {
    match f {
        Formula::Implies(a, b) if mark_of(a).is_some() => strip(b),
        Formula::Implies(a, b) => Formula::Implies(Box::new(strip(a)), Box::new(strip(b))),
        Formula::Not(a) => Formula::Not(Box::new(strip(a))),
        Formula::And(fs) => Formula::And(fs.iter().map(strip).collect()),
        Formula::Or(fs) => Formula::Or(fs.iter().map(strip).collect()),
        Formula::Forall { var, lo, hi, body } => {
            Formula::Forall { var: var.clone(), lo: lo.clone(), hi: hi.clone(), body: Box::new(strip(body)) }
        }
        Formula::Exists { var, lo, hi, body } => {
            Formula::Exists { var: var.clone(), lo: lo.clone(), hi: hi.clone(), body: Box::new(strip(body)) }
        }
        _ => f.clone(),
    }
}

struct Leaf {
    mark: Option<usize>,
    hyps: Vec<Formula>,
    goal: Formula,
}

/// Divide a goal into its parts. Each part has the facts that are known at that point.
fn split(hyps: &[Formula], goal: &Formula, mark: Option<usize>, out: &mut Vec<Leaf>) {
    match goal {
        Formula::True => {}
        Formula::And(fs) => fs.iter().for_each(|f| split(hyps, f, mark, out)),
        Formula::Implies(a, b) => match mark_of(a) {
            Some(k) => split(hyps, b, Some(k), out),
            None => {
                let mut next = hyps.to_vec();
                next.push(strip(a));
                split(&next, b, mark, out);
            }
        },
        Formula::Forall { var, lo, hi, body } => {
            let fresh = format!("{var}__sk_{}", out.len());
            let v = Term::var(&fresh);
            let mut next = hyps.to_vec();
            next.push(Formula::Le(lo.clone(), v.clone()));
            next.push(Formula::Lt(v.clone(), hi.clone()));
            split(&next, &body.subst(var, &v), mark, out);
        }
        _ => out.push(Leaf { mark, hyps: hyps.to_vec(), goal: strip(goal) }),
    }
}

impl VcgContext<'_> {
    fn mark(&self, f: Formula, why: Why, expr: Span, what: &'static str) -> Formula {
        let Some(marks) = &self.marks else { return f };
        let mut marks = marks.borrow_mut();
        marks.push(Mark { why, expr, what });
        Formula::Implies(Box::new(Formula::Eq(Term::var(MARK), Term::int(marks.len() as i128 - 1))), Box::new(f))
    }

    /// `f` is the condition `e`. Mark each part of an `&&`.
    pub(super) fn mark_expr(&self, e: &Expr, f: Formula, why: Why) -> Formula {
        if self.marks.is_none() {
            return f;
        }
        let mut parts = Vec::new();
        let mut todo = vec![e];
        while let Some(e) = todo.pop() {
            match &e.kind {
                ExprKind::Binary { op: BinOp::And, lhs, rhs } => todo.extend([rhs.as_ref(), lhs.as_ref()]),
                _ => parts.push(e),
            }
        }
        if parts.len() == 1 {
            return self.mark(f, why, e.span, "");
        }
        let lifted: Result<Vec<_>, _> =
            parts.iter().map(|p| self.lift_formula(p).map(|f| self.mark(f, why, p.span, ""))).collect();
        lifted.map_or(f, Formula::and)
    }

    pub(super) fn mark_invariants(&self, exprs: &[Expr], list: &[Formula], why: Why) -> Formula {
        Formula::and(exprs.iter().zip(list).map(|(e, f)| self.mark_expr(e, f.clone(), why)).collect())
    }

    /// `f` says that the `decreases` value of a recursive call is smaller.
    pub(super) fn mark_call_decreases(&self, f: Formula, call: Span, dec: &Expr) -> Formula {
        self.mark(f, Why::CallDecreases(call), dec.span, "")
    }

    /// Mark the safety conditions that the expression `e` adds to `out`, from `start`.
    pub(super) fn mark_safety(&self, e: &Expr, start: usize, out: &mut [Formula]) {
        if self.marks.is_none() {
            return;
        }
        let what = match &e.kind {
            ExprKind::Index { .. } | ExprKind::SliceRange { .. } => "the index is always in the range",
            ExprKind::Binary { op: BinOp::Div | BinOp::Mod, .. } => "this division is always possible",
            _ => "the result always fits in its type",
        };
        for f in &mut out[start..] {
            if !matches!(f, Formula::Implies(a, _) if mark_of(a).is_some()) {
                *f = self.mark(std::mem::replace(f, Formula::True), Why::Safe, e.span, what);
            }
        }
    }

    /// The error for a condition that is not proved. `None` if this is not the second look at the
    /// proof, or if each part is proved.
    pub(super) fn explain(&self, hyps: &[Formula], goal: &Formula, title: &str, at: Span) -> Option<Diag> {
        let marks = self.marks.as_ref()?.borrow();
        let hyps: Vec<Formula> = hyps.iter().map(strip).collect();
        let mut leaves = Vec::new();
        split(&hyps, goal, None, &mut leaves);
        let end = Instant::now() + FIND_TIME;
        let mut first: Option<(Leaf, String, Vec<String>)> = None;
        for leaf in leaves {
            if Instant::now() > end {
                break;
            }
            let all = augment_hyps_with_recursive_spec_axioms(&leaf.hyps, &leaf.goal, &self.specs);
            let fast = with_limit(end, || omega::prove_with_bounds(&all, &leaf.goal, &self.arr_bounds));
            let Err(reason) = fast else { continue };
            let values = self.example(&all, &leaf.goal, &self.names(&leaf));
            let done = !values.is_empty();
            let prove = || omega_trace::prove_with_bounds_and_witnesses_traced(&all, &leaf.goal, &[], &self.arr_bounds);
            if !done && first.is_none() && with_limit(end.max(Instant::now() + EXAMPLE_TIME), prove).is_ok() {
                continue;
            }
            if first.is_none() || done {
                first = Some((leaf, reason, values));
            }
            if done {
                break;
            }
        }
        let (leaf, reason, values) = first?;
        let mark = leaf.mark.and_then(|k| marks.get(k));
        let what = match mark.map(|m| m.why) {
            Some(Why::Ensures) => "cannot prove this `ensures` condition".to_string(),
            Some(Why::InvariantStart) => "cannot prove this `invariant` at the start of the loop".to_string(),
            Some(Why::InvariantTurn) => "cannot prove that each turn of the loop keeps this `invariant`".to_string(),
            Some(Why::Requires(_)) => "cannot prove a condition that this call requires".to_string(),
            Some(Why::Assert) => "cannot prove this condition".to_string(),
            Some(Why::Decreases) => "cannot prove that this `decreases` value becomes smaller and stays 0 or more".to_string(),
            Some(Why::CallDecreases(_)) => "cannot prove that `decreases` is smaller for this recursive call".to_string(),
            Some(Why::Safe) => format!("cannot prove that {}", mark.map_or("", |m| m.what)),
            None => "cannot prove a necessary condition".to_string(),
        };
        let span = match mark {
            Some(Mark { why: Why::Requires(call) | Why::CallDecreases(call), .. }) => *call,
            Some(m) => m.expr,
            None => at,
        };
        let mut d = Diag::error("F401", span, format!("{title} failed: {what}"));
        if let Some(Mark { why: Why::Requires(_), expr, .. }) = mark {
            d = d.with_secondary_label(*expr, "the call requires this");
        }
        let names = self.names(&leaf);
        let need = names.text(&as_condition(&leaf.goal).to_string());
        if need.len() <= 240 && !need.contains("__") {
            d = d.with_note(format!("must be true here: {need}"));
        }
        Some(if !values.is_empty() {
            let d = d.with_note(format!("it is false for: {}", values.join(", ")));
            let d = if names.loops {
                d.with_note("these values agree with each `invariant`. If they are not possible, make an `invariant` stronger".to_string())
            } else {
                d
            };
            if values.iter().any(|v| v.contains("(...)")) {
                d.with_note("the proof knows only the `ensures` of a called function. If its result is not possible, make that `ensures` stronger".to_string())
            } else {
                d
            }
        } else if reason.contains("limit") {
            d.with_note("the search stopped at its limit. Prove smaller steps with `assert` first".to_string())
        } else {
            d.with_note("no example was found. The condition can be true, but the prover needs more facts".to_string())
        })
    }

    fn names(&self, leaf: &Leaf) -> Names {
        let mut vars = BTreeSet::new();
        leaf.hyps.iter().chain([&leaf.goal]).for_each(|f| f.collect_vars(&mut vars));
        // The result of a call of `f` is `f__havoc_N`. A later call has a smaller N.
        let mut results: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
        for v in &vars {
            let Some((f, rest)) = v.split_once("__havoc_") else { continue };
            let n = rest.split("__").next().and_then(|n| n.parse().ok());
            let mut fns = self.fn_contracts.values().chain(self.methods.values());
            if let (Some(n), true) = (n, fns.any(|d| d.name == f)) {
                results.entry(f).or_default().insert(n);
            }
        }
        let mut calls = BTreeMap::new();
        for (f, list) in results {
            for (i, n) in list.iter().rev().enumerate() {
                let call = if list.len() == 1 { format!("{f}(...)") } else { format!("{f}(...)#{}", i + 1) };
                calls.insert(format!("{f}__havoc_{n}"), call);
            }
        }
        Names { calls, loops: vars.iter().any(|v| v.contains("__let_") && v.contains("__havoc_")) }
    }

    /// Small values for the variables that make `hyps` true and `goal` false. Each example is
    /// calculated again from the formulas before it is used.
    fn example(&self, hyps: &[Formula], goal: &Formula, names: &Names) -> Vec<String> {
        let mut facts = hyps.to_vec();
        facts.push(Formula::not(goal.clone()));
        let mut search = Search {
            bounds: &self.arr_bounds,
            end: Instant::now() + EXAMPLE_TIME,
            found: Model::default(),
        };
        if !search.solve(facts, &mut Model::default()) {
            return Vec::new();
        }
        let mut goal_vars = BTreeSet::new();
        goal.collect_vars(&mut goal_vars);
        self.show(&search.found, &goal_vars, names)
    }

    fn show(&self, m: &Model, first: &BTreeSet<String>, names: &Names) -> Vec<String> {
        // Two values of the same variable can be in a formula. Use the one that the goal reads, or
        // the last one.
        let mut vars: BTreeMap<String, (&String, &BigInt)> = BTreeMap::new();
        for (raw, v) in &m.vars {
            let name = names.slots(raw);
            let rank = |n: &String| (first.contains(n), n.len(), n.clone());
            if vars.get(&name).is_none_or(|(old, _)| rank(raw) > rank(old)) {
                vars.insert(name, (raw, v));
            }
        }
        let values: BTreeMap<String, &BigInt> = vars.iter().map(|(n, (_, v))| (n.clone(), *v)).collect();
        let mut out: Vec<(bool, String)> = Vec::new();
        let mut done: Vec<String> = Vec::new();
        for (raw, schema) in &self.var_enum_tys {
            let name = names.slots(raw);
            if raw.contains("__v") || done.contains(&name) || !values.contains_key(&enum_tag_var(&name)) {
                continue;
            }
            if let Some(text) = show_enum(&name, schema, &values) {
                out.push((true, format!("{} = {text}", clean_name(&name))));
                done.push(name);
            }
        }
        for (name, (raw, v)) in &vars {
            let text = clean_name(name);
            let other = text.starts_with("old(") && !first.contains(*raw);
            if done.iter().any(|d| name.starts_with(&format!("{d}__"))) || text.contains("__") || other {
                continue;
            }
            let text = match self.var_int_tys.get(name.as_str()).or_else(|| self.var_int_tys.get(raw.as_str())) {
                Some(super::types::IntType::Bool) => format!("{text} = {}", !v.is_zero()),
                _ => format!("{text} = {}", v.to_decimal()),
            };
            out.push((first.contains(*raw), text));
        }
        let mut lens = BTreeMap::new();
        for (raw, v) in &m.lens {
            lens.insert(format!("{}.len = {}", clean_name(&names.slots(raw)), v.to_decimal()), ());
        }
        for ((raw, i), v) in &m.cells {
            lens.insert(format!("{}[{}] = {}", clean_name(&names.slots(raw)), i.to_decimal(), v.to_decimal()), ());
        }
        out.extend(lens.into_keys().filter(|t| !t.contains("__")).map(|t| (true, t)));
        out.sort_by_key(|(goal, _)| !goal);
        let more = out.len() > 10;
        let mut out: Vec<String> = out.into_iter().take(10).map(|(_, t)| t).collect();
        if more {
            out.push("...".to_string());
        }
        out
    }
}

fn show_enum(at: &str, s: &EnumSchema, values: &BTreeMap<String, &BigInt>) -> Option<String> {
    let vi = values.get(&enum_tag_var(at))?.to_usize()?;
    let (name, _) = s.variants.get(vi)?;
    let name = if matches!(s.base_name.as_str(), "Option" | "Result") { name.clone() } else { format!("{}::{name}", s.name) };
    let mut args = Vec::new();
    for (pi, p) in s.pays[vi].iter().enumerate() {
        let slot = enum_payload_var(at, vi, pi);
        let num = |n: &str| values.get(n).map_or("_".to_string(), |v| v.to_decimal());
        args.push(match p {
            PayTy::Int(_) => num(&slot),
            PayTy::Enum(e) => show_enum(&slot, e, values).unwrap_or("_".to_string()),
            PayTy::Struct(st, leaves) => {
                let fields: Vec<String> = leaves
                    .iter()
                    .map(|(path, _)| format!("{}: {}", path.join("."), num(&super::types::struct_path_var(&slot, path))))
                    .collect();
                format!("{st} {{ {} }}", fields.join(", "))
            }
        });
    }
    Some(if args.is_empty() { name } else { format!("{name}({})", args.join(", ")) })
}

/// `(if c then 1 else 0) != 0` is `c`.
fn as_condition(f: &Formula) -> &Formula {
    match f {
        Formula::Ne(Term::Ite { cond, then_t, else_t }, Term::Int(z))
            if z.is_zero() && **then_t == Term::int(1) && **else_t == Term::int(0) => cond,
        _ => f,
    }
}

/// The names that a message uses for the variables of a condition.
struct Names {
    /// `f__havoc_3` is `f(...)`, the result of a call.
    calls: BTreeMap<String, String>,
    /// A loop can change a variable.
    loops: bool,
}

impl Names {
    /// Remove the numbers that make each value of a variable different.
    fn slots(&self, name: &str) -> String {
        let end = name.find("__havoc_").map(|i| {
            let n = i + "__havoc_".len();
            n + name[n..].bytes().take_while(u8::is_ascii_digit).count()
        });
        if let Some((end, call)) = end.and_then(|e| Some((e, self.calls.get(&name[..e])?))) {
            return format!("{call}{}", &name[end..]);
        }
        let mut out = name.to_string();
        for tag in ["__let_", "__havoc_", "__sk_"] {
            while let Some(i) = out.find(tag) {
                let digits = out[i + tag.len()..].bytes().take_while(u8::is_ascii_digit).count();
                if digits == 0 {
                    break;
                }
                out.replace_range(i..i + tag.len() + digits, "");
            }
        }
        out
    }

    /// Clean each name in a formula that is text.
    fn text(&self, text: &str) -> String {
        let mut out = String::new();
        let mut word = String::new();
        for c in text.chars().chain([' ']) {
            if c.is_ascii_alphanumeric() || c == '_' {
                word.push(c);
                continue;
            }
            out.push_str(&clean_name(&self.slots(&word)));
            word.clear();
            out.push(c);
        }
        out.pop();
        out
    }
}

/// The name in the program: `__old_p__f_x` is `old(p.x)`.
fn clean_name(name: &str) -> String {
    match name.strip_prefix("__old_") {
        Some(rest) => format!("old({})", clean_name(rest)),
        None => name.replace("__f_", "."),
    }
}

#[derive(Clone, Default)]
struct Model {
    vars: BTreeMap<String, BigInt>,
    lens: BTreeMap<String, BigInt>,
    cells: BTreeMap<(String, BigInt), BigInt>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Unknown {
    Len(String),
    Var(String),
    Cell(String, BigInt),
}

impl Unknown {
    fn term(&self) -> Term {
        match self {
            Unknown::Len(a) => Term::Len(a.clone()),
            Unknown::Var(v) => Term::var(v),
            Unknown::Cell(a, i) => Term::Select { arr: a.clone(), idx: Box::new(Term::Int(i.clone())) },
        }
    }
}

struct Search<'a> {
    bounds: &'a BTreeMap<String, (BigInt, BigInt)>,
    end: Instant,
    found: Model,
}

impl Search<'_> {
    fn possible(&self, facts: &[Formula]) -> bool {
        with_limit(self.end, || omega::prove_with_bounds_budget(facts, &Formula::False, self.bounds, 48)).is_err()
    }

    /// Give a value to one unknown after the other. All the facts become `True`, or the search goes
    /// back to the last choice.
    fn solve(&mut self, facts: Vec<Formula>, m: &mut Model) -> bool {
        let mut left = Vec::new();
        for f in &facts {
            match reduce(f, m) {
                Formula::True => {}
                Formula::False => return false,
                Formula::And(fs) => left.extend(fs),
                f => left.push(f),
            }
        }
        if left.is_empty() {
            // Calculate all the facts again with the complete example.
            self.found = m.clone();
            return facts.iter().all(|f| reduce(f, m) == Formula::True);
        }
        let mut unknowns = BTreeSet::new();
        let mut nums = BTreeSet::new();
        for f in &left {
            look_f(f, &mut Vec::new(), &mut unknowns, &mut nums);
        }
        if m.vars.len() + m.lens.len() + m.cells.len() >= MAX_VALUES {
            return false;
        }
        let Some(u) = unknowns.into_iter().next() else { return false };
        let mut tries: BTreeSet<(BigInt, BigInt)> = BTreeSet::new();
        for n in (0..5).map(BigInt::from_i128).chain(nums.into_iter().take(40)) {
            for d in [-1, 0, 1] {
                let v = n.add(&BigInt::from_i128(d));
                tries.insert((v.abs(), v.clone()));
                if d == 0 {
                    tries.insert((v.abs(), v.neg_val()));
                }
            }
        }
        let t = u.term();
        for (_, v) in tries {
            if Instant::now() > self.end {
                return false;
            }
            if let Unknown::Cell(a, _) = &u {
                if self.bounds.get(a).is_some_and(|(lo, hi)| &v < lo || &v > hi) {
                    continue;
                }
            }
            if matches!(u, Unknown::Len(_)) && v.is_neg() {
                continue;
            }
            let mut with = left.clone();
            with.push(Formula::Eq(t.clone(), Term::Int(v.clone())));
            if !self.possible(&with) {
                continue;
            }
            let mut next = m.clone();
            match &u {
                Unknown::Len(a) => next.lens.insert(a.clone(), v),
                Unknown::Var(n) => next.vars.insert(n.clone(), v),
                Unknown::Cell(a, i) => next.cells.insert((a.clone(), i.clone()), v),
            };
            if self.solve(left.clone(), &mut next) {
                // The facts of this step are part of the facts of the step before.
                let all = self.found.clone();
                return facts.iter().all(|f| reduce(f, &all) == Formula::True);
            }
        }
        false
    }
}

fn look_f(f: &Formula, bound: &mut Vec<String>, out: &mut BTreeSet<Unknown>, nums: &mut BTreeSet<BigInt>) {
    match f {
        Formula::True | Formula::False => {}
        Formula::Eq(a, b) | Formula::Ne(a, b) | Formula::Lt(a, b) | Formula::Le(a, b) | Formula::Gt(a, b) | Formula::Ge(a, b) => {
            look_t(a, bound, out, nums);
            look_t(b, bound, out, nums);
        }
        Formula::Not(a) => look_f(a, bound, out, nums),
        Formula::And(fs) | Formula::Or(fs) => fs.iter().for_each(|f| look_f(f, bound, out, nums)),
        Formula::Implies(a, b) => {
            look_f(a, bound, out, nums);
            look_f(b, bound, out, nums);
        }
        Formula::Forall { var, lo, hi, body } | Formula::Exists { var, lo, hi, body } => {
            look_t(lo, bound, out, nums);
            look_t(hi, bound, out, nums);
            bound.push(var.clone());
            look_f(body, bound, out, nums);
            bound.pop();
        }
    }
}

fn look_t(t: &Term, bound: &mut Vec<String>, out: &mut BTreeSet<Unknown>, nums: &mut BTreeSet<BigInt>) {
    match t {
        Term::Int(v) => {
            nums.insert(v.clone());
        }
        Term::Var(v) => {
            if !bound.contains(v) {
                out.insert(Unknown::Var(v.clone()));
            }
        }
        Term::Len(a) => {
            out.insert(Unknown::Len(a.clone()));
        }
        Term::Select { arr, idx } => match idx.as_ref() {
            Term::Int(i) => {
                out.insert(Unknown::Cell(arr.clone(), i.clone()));
            }
            i => look_t(i, bound, out, nums),
        },
        Term::Ite { cond, then_t, else_t } => {
            look_f(cond, bound, out, nums);
            look_t(then_t, bound, out, nums);
            look_t(else_t, bound, out, nums);
        }
        Term::Add(a, b) | Term::Sub(a, b) | Term::Mul(a, b) | Term::Div(a, b) | Term::Mod(a, b) | Term::BitAnd(a, b)
        | Term::BitOr(a, b) | Term::BitXor(a, b) | Term::Shl(a, b) | Term::Shr(a, b) => {
            look_t(a, bound, out, nums);
            look_t(b, bound, out, nums);
        }
        // There is no value for these, so a fact that contains one never becomes `True`.
        Term::RangeCount { .. } | Term::RangeProd { .. } | Term::Uninterp { .. } => {}
    }
}

fn reduce(f: &Formula, m: &Model) -> Formula {
    let cmp = |a: &Term, b: &Term, ok: fn(std::cmp::Ordering) -> bool, make: fn(Term, Term) -> Formula| {
        match (value(a, m), value(b, m)) {
            (Term::Int(a), Term::Int(b)) => if ok(a.cmp(&b)) { Formula::True } else { Formula::False },
            (a, b) => make(a, b),
        }
    };
    match f {
        Formula::True | Formula::False => f.clone(),
        Formula::Eq(a, b) => cmp(a, b, |o| o.is_eq(), Formula::Eq),
        Formula::Ne(a, b) => cmp(a, b, |o| o.is_ne(), Formula::Ne),
        Formula::Lt(a, b) => cmp(a, b, |o| o.is_lt(), Formula::Lt),
        Formula::Le(a, b) => cmp(a, b, |o| o.is_le(), Formula::Le),
        Formula::Gt(a, b) => cmp(a, b, |o| o.is_gt(), Formula::Gt),
        Formula::Ge(a, b) => cmp(a, b, |o| o.is_ge(), Formula::Ge),
        Formula::Not(a) => match reduce(a, m) {
            Formula::True => Formula::False,
            Formula::False => Formula::True,
            a => Formula::Not(Box::new(a)),
        },
        Formula::And(fs) => Formula::and(fs.iter().map(|f| reduce(f, m)).collect()),
        Formula::Or(fs) => Formula::or(fs.iter().map(|f| reduce(f, m)).collect()),
        Formula::Implies(a, b) => match (reduce(a, m), reduce(b, m)) {
            (Formula::False, _) | (_, Formula::True) => Formula::True,
            (Formula::True, b) => b,
            (a, b) => Formula::Implies(Box::new(a), Box::new(b)),
        },
        Formula::Forall { var, lo, hi, body } | Formula::Exists { var, lo, hi, body } => {
            let all = matches!(f, Formula::Forall { .. });
            let (lo, hi) = (value(lo, m), value(hi, m));
            if let (Term::Int(a), Term::Int(b)) = (&lo, &hi) {
                if let Some(n) = b.sub(a).to_i128().filter(|n| *n <= MAX_RANGE) {
                    let parts = (0..n.max(0))
                        .map(|k| reduce(&body.subst(var, &Term::Int(a.add(&BigInt::from_i128(k)))), m))
                        .collect();
                    return if all { Formula::and(parts) } else { Formula::or(parts) };
                }
            }
            let body = body.clone();
            if all {
                Formula::Forall { var: var.clone(), lo, hi, body }
            } else {
                Formula::Exists { var: var.clone(), lo, hi, body }
            }
        }
    }
}

fn value(t: &Term, m: &Model) -> Term {
    type Op = fn(&BigInt, &BigInt) -> Option<BigInt>;
    let two = |a: &Term, b: &Term, op: Op, make: fn(Box<Term>, Box<Term>) -> Term| {
        let (a, b) = (value(a, m), value(b, m));
        if let (Term::Int(x), Term::Int(y)) = (&a, &b) {
            if let Some(v) = op(x, y) {
                return Term::Int(v);
            }
        }
        make(Box::new(a), Box::new(b))
    };
    match t {
        Term::Int(_) | Term::RangeCount { .. } | Term::RangeProd { .. } | Term::Uninterp { .. } => t.clone(),
        Term::Var(v) => m.vars.get(v).map_or_else(|| t.clone(), |v| Term::Int(v.clone())),
        Term::Len(a) => m.lens.get(a).map_or_else(|| t.clone(), |v| Term::Int(v.clone())),
        Term::Select { arr, idx } => {
            let idx = value(idx, m);
            if let Term::Int(i) = &idx {
                if let Some(v) = m.cells.get(&(arr.clone(), i.clone())) {
                    return Term::Int(v.clone());
                }
            }
            Term::Select { arr: arr.clone(), idx: Box::new(idx) }
        }
        Term::Ite { cond, then_t, else_t } => match reduce(cond, m) {
            Formula::True => value(then_t, m),
            Formula::False => value(else_t, m),
            c => Term::Ite { cond: Box::new(c), then_t: Box::new(value(then_t, m)), else_t: Box::new(value(else_t, m)) },
        },
        Term::Add(a, b) => two(a, b, |x, y| Some(x.add(y)), Term::Add),
        Term::Sub(a, b) => two(a, b, |x, y| Some(x.sub(y)), Term::Sub),
        Term::Mul(a, b) => two(a, b, |x, y| Some(x.mul(y)), Term::Mul),
        Term::Div(a, b) => two(a, b, |x, y| (not_neg(x, y) && y.is_pos()).then(|| x.div_rem_pos(y).0), Term::Div),
        Term::Mod(a, b) => two(a, b, |x, y| (not_neg(x, y) && y.is_pos()).then(|| x.div_rem_pos(y).1), Term::Mod),
        Term::BitAnd(a, b) => two(a, b, |x, y| not_neg(x, y).then(|| x.bitand_nn(y)), Term::BitAnd),
        Term::BitOr(a, b) => two(a, b, |x, y| not_neg(x, y).then(|| x.bitor_nn(y)), Term::BitOr),
        Term::BitXor(a, b) => two(a, b, |x, y| not_neg(x, y).then(|| x.bitxor_nn(y)), Term::BitXor),
        Term::Shl(a, b) => two(a, b, |x, y| y.to_u32().filter(|n| !x.is_neg() && *n < 128).map(|n| x.shl_nn(n)), Term::Shl),
        Term::Shr(a, b) => two(a, b, |x, y| y.to_u32().filter(|n| !x.is_neg() && *n < 128).map(|n| x.shr_nn(n)), Term::Shr),
    }
}

fn not_neg(x: &BigInt, y: &BigInt) -> bool {
    !x.is_neg() && !y.is_neg()
}
