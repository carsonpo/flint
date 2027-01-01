//! Flint Tier-2 Formal Verification Kernel (WP VCG + `omega` LIA/Forall solver + `simp` unfolding
//! + Lean-style `theorem`/`lemma` proof checker) with content-addressed SHA-256 proof caching.
//!
//! Pure (`with {}`) functions declaring `requires` / `ensures` / `proof` are lowered into
//! Floyd-Hoare Weakest-Precondition verification conditions (loop entry, loop preservation
//! with full havoc of modified scalars & arrays, loop termination without wraparound,
//! exit implication, and postcondition) and discharged by refuting `hyps ∧ ¬goal` over
//! linear integer arithmetic + sound universal quantification (`forall`) + congruence closure
//! + 1-step inductive `RangeCount` unfolding.
//!
//! Standalone `theorem` / `lemma` declarations emit zero runtime code and support structured
//! Lean-style proofs (`intro`, `assert`, `use_lemma`, `by_cases`, `induction`, `omega`, `simp`).
//! Circular lemma dependencies and unverified `sorry` are strictly rejected by default.

pub mod bigint;
pub(crate) mod bv;
mod cache;
mod deps;
pub mod logic;
pub mod omega;
pub(crate) mod omega_trace;
pub mod req_sat;
pub mod trace;
pub mod vcg;

use deps::{Closure, DepIndex, Root};
use flint_core::{Diag, Span};
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const KERNEL_VERSION: &str = "flint-vcg-omega-v7";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProofItemKind {
    Theorem,
    Lemma,
    Function,
}

#[derive(Debug, Clone)]
pub struct LoopCertSummary {
    pub invariants: Vec<String>,
    pub decreases: String,
}

#[derive(Debug, Clone)]
pub struct ProofRecord {
    pub kind: ProofItemKind,
    pub fn_name: String,
    pub signature: String,
    pub requires: Vec<String>,
    pub ensures: Vec<String>,
    pub loops: Vec<LoopCertSummary>,
    pub lemmas_used: Vec<String>,
    pub unproven_termination_deps: Vec<String>,
    pub sorry_count: usize,
    pub content_hash: String,
    pub cache_hit: bool,
    pub obligations: Vec<String>,
    /// Time to prove this item, or to read its proof from the cache.
    pub time: std::time::Duration,
}

/// Time of the proofs about one `spec fn` (they have no `ProofRecord`).
#[derive(Debug, Clone)]
pub struct ProofTime {
    pub name: String,
    pub cache_hit: bool,
    pub time: std::time::Duration,
}

#[derive(Debug, Clone)]
pub struct ProofReport {
    pub kernel_version: String,
    pub records: Vec<ProofRecord>,
    pub sorry_count: usize,
    pub traces: Vec<trace::VcTrace>,
    pub warnings: Vec<Diag>,
    /// Concrete mangled generic instances of verified generic functions actually proved.
    pub proven_generic_instances: BTreeSet<String>,
    pub spec_times: Vec<ProofTime>,
    /// With `verify_only`: the theorems and functions that have a proof but were not proved.
    pub not_proved: usize,
}

/// Cross-check the concrete generic instances created by the compiler's monomorphizer
/// (`flint-check::monomorph`) against the generic instances actually proved by `flint-proof`.
/// Any compiled instance of a verified generic function that lacks its own proof is a hard `F401` error.
pub fn verify_compiled_generic_coverage(
    prog: &Program,
    report: &ProofReport,
    compiled_fn_origins: &BTreeMap<String, (String, Vec<TypeExpr>)>,
) -> Vec<Diag> {
    if compiled_fn_origins.is_empty() {
        return Vec::new();
    }
    let mut verified_templates: BTreeMap<&str, Span> = BTreeMap::new();
    for item in &prog.items {
        if let Item::Fn(f) = item {
            if !f.is_spec
                && !f.type_params.is_empty()
                && (!f.ensures.is_empty()
                    || f.proof.is_some()
                    || !f.requires.is_empty()
                    || f.decreases.is_some())
            {
                verified_templates.insert(f.name.as_str(), f.name_span);
            }
        }
    }
    if verified_templates.is_empty() {
        return Vec::new();
    }
    let mut diags = Vec::new();
    for (mangled, (tmpl_name, cargs)) in compiled_fn_origins {
        if let Some(&span) = verified_templates.get(tmpl_name.as_str()) {
            if !report.proven_generic_instances.contains(mangled) {
                let args_s: Vec<String> = cargs.iter().map(|a| format!("{a:?}")).collect();
                diags.push(Diag::error(
                    "F401",
                    span,
                    format!(
                        "compiled generic instantiation `{mangled}` of verified generic `{tmpl_name}<{}>` was not proved by the verifier",
                        args_s.join(", ")
                    ),
                ));
            }
        }
    }
    diags
}

#[derive(Debug, Clone, Copy, Default)]
pub struct VerifyOptions {
    /// When `false` (default), any `sorry` in a theorem or function proof is rejected with `F402`.
    /// When `true`, `sorry` is recorded and counted explicitly in `ProofReport::sorry_count`.
    pub allow_sorry: bool,
    /// When `true`, emit independently checkable proof traces for every discharged VC.
    pub emit_trace: bool,
    /// When `true`, reject with `F401` any verified function/method whose termination
    /// depends directly or transitively on an unproven function/method.
    pub strict_termination: bool,
    /// Optional cap on internal worker threads (e.g. `Some(1)` inside parallel test harnesses
    /// to avoid thread oversubscription). `None` uses `proof_worker_count()`.
    pub max_workers: Option<usize>,
}

pub fn verify_program(prog: &Program, cache_dir: Option<&Path>) -> Result<ProofReport, Vec<Diag>> {
    verify_program_with_options(prog, cache_dir, VerifyOptions::default())
}

/// Whether no target has both flags: two architectures, two systems, or a system that does not
/// run on that architecture.
fn no_target_has_both(a: &str, b: &str) -> bool {
    const TARGETS: [&[&str]; 5] = [
        &["arm64", "macos"],
        &["arm64", "linux"],
        &["x86_64", "linux"],
        &["x86_64", "windows"],
        &["wasm32"],
    ];
    let known = |f: &str| TARGETS.iter().any(|t| t.contains(&f));
    known(a) && known(b) && !TARGETS.iter().any(|t| t.contains(&a) && t.contains(&b))
}

type CfgSets = Option<(BTreeSet<String>, BTreeSet<String>)>;

fn extract_cfg_sets(attrs: &[Attr]) -> CfgSets {
    if attrs.is_empty() {
        return None;
    }
    let mut pos = BTreeSet::new();
    let mut neg = BTreeSet::new();
    for a in attrs {
        if a.name == "cfg" {
            for arg in &a.args {
                if let Some(rest) = arg.strip_prefix('!') {
                    neg.insert(rest.to_string());
                } else if let Some(rest) = arg.strip_prefix("not(").and_then(|s| s.strip_suffix(')')) {
                    neg.insert(rest.trim().to_string());
                } else {
                    pos.insert(arg.clone());
                }
            }
        }
    }
    if pos.is_empty() && neg.is_empty() {
        None
    } else {
        Some((pos, neg))
    }
}

fn cfgs_mutually_exclusive(a: &CfgSets, b: &CfgSets) -> bool {
    let (Some(a), Some(b)) = (a, b) else {
        return false;
    };
    if a.0.iter().any(|f| b.1.contains(f)) || b.0.iter().any(|f| a.1.contains(f)) {
        return true;
    }
    for fa in &a.0 {
        if b.0.iter().any(|fb| no_target_has_both(fa, fb)) {
            return true;
        }
    }
    false
}

fn check_no_duplicate_defs(prog: &Program) -> Vec<Diag> {
    let mut diags = Vec::new();
    let mut fns: BTreeMap<&str, Vec<(CfgSets, Span)>> = BTreeMap::new();
    let mut types: BTreeMap<&str, Vec<(CfgSets, Span)>> = BTreeMap::new();
    let mut consts: BTreeMap<&str, Vec<(CfgSets, Span)>> = BTreeMap::new();
    let mut methods: BTreeMap<(&str, &str), Vec<(CfgSets, Span)>> = BTreeMap::new();

    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                let cfg = extract_cfg_sets(&f.attrs);
                let prevs = fns.entry(f.name.as_str()).or_default();
                if let Some((_, psp)) = prevs.iter().find(|(pc, _)| !cfgs_mutually_exclusive(pc, &cfg)) {
                    diags.push(
                        Diag::error("F401", f.name_span, format!("duplicate function `{}`", f.name))
                            .with_secondary_label(*psp, format!("previous definition of `{}` here", f.name)),
                    );
                }
                prevs.push((cfg, f.name_span));
            }
            Item::ExternFn(ef) => {
                let cfg = extract_cfg_sets(&ef.attrs);
                let prevs = fns.entry(ef.name.as_str()).or_default();
                if let Some((_, psp)) = prevs.iter().find(|(pc, _)| !cfgs_mutually_exclusive(pc, &cfg)) {
                    diags.push(
                        Diag::error("F401", ef.name_span, format!("duplicate function `{}`", ef.name))
                            .with_secondary_label(*psp, format!("previous definition of `{}` here", ef.name)),
                    );
                }
                prevs.push((cfg, ef.name_span));
            }
            Item::Theorem(t) => {
                let cfg: CfgSets = None;
                let prevs = fns.entry(t.name.as_str()).or_default();
                if let Some((_, psp)) = prevs.iter().find(|(pc, _)| !cfgs_mutually_exclusive(pc, &cfg)) {
                    diags.push(
                        Diag::error("F401", t.name_span, format!("duplicate theorem/function `{}`", t.name))
                            .with_secondary_label(*psp, format!("previous definition of `{}` here", t.name)),
                    );
                }
                prevs.push((cfg, t.name_span));
            }
            Item::Struct(s) => {
                let cfg = extract_cfg_sets(&s.attrs);
                let prevs = types.entry(s.name.as_str()).or_default();
                if let Some((_, psp)) = prevs.iter().find(|(pc, _)| !cfgs_mutually_exclusive(pc, &cfg)) {
                    diags.push(
                        Diag::error("F401", s.name_span, format!("duplicate struct/type `{}`", s.name))
                            .with_secondary_label(*psp, format!("previous definition of `{}` here", s.name)),
                    );
                }
                prevs.push((cfg, s.name_span));
                let mut seen_fields: BTreeMap<&str, Span> = BTreeMap::new();
                for (fname, _, fsp) in &s.fields {
                    if let Some(&psp) = seen_fields.get(fname.as_str()) {
                        diags.push(
                            Diag::error("F401", *fsp, format!("duplicate field `{fname}` in struct `{}`", s.name))
                                .with_secondary_label(psp, format!("previous field `{fname}` here")),
                        );
                    } else {
                        seen_fields.insert(fname.as_str(), *fsp);
                    }
                }
            }
            Item::Enum(e) => {
                let cfg = extract_cfg_sets(&e.attrs);
                let prevs = types.entry(e.name.as_str()).or_default();
                if let Some((_, psp)) = prevs.iter().find(|(pc, _)| !cfgs_mutually_exclusive(pc, &cfg)) {
                    diags.push(
                        Diag::error("F401", e.name_span, format!("duplicate enum/type `{}`", e.name))
                            .with_secondary_label(*psp, format!("previous definition of `{}` here", e.name)),
                    );
                }
                prevs.push((cfg, e.name_span));
                let mut seen_variants: BTreeMap<&str, Span> = BTreeMap::new();
                for v in &e.variants {
                    if let Some(&psp) = seen_variants.get(v.name.as_str()) {
                        diags.push(
                            Diag::error("F401", v.span, format!("duplicate variant `{}` in enum `{}`", v.name, e.name))
                                .with_secondary_label(psp, format!("previous variant `{}` here", v.name)),
                        );
                    } else {
                        seen_variants.insert(v.name.as_str(), v.span);
                    }
                }
            }
            Item::Const(c) => {
                let cfg = extract_cfg_sets(&c.attrs);
                let prevs = consts.entry(c.name.as_str()).or_default();
                if let Some((_, psp)) = prevs.iter().find(|(pc, _)| !cfgs_mutually_exclusive(pc, &cfg)) {
                    diags.push(
                        Diag::error("F401", c.span, format!("duplicate constant `{}`", c.name))
                            .with_secondary_label(*psp, format!("previous definition of `{}` here", c.name)),
                    );
                }
                prevs.push((cfg, c.span));
            }
            Item::Impl(imp) => {
                let icfg = extract_cfg_sets(&imp.attrs);
                for m in &imp.methods {
                    let mcfg = match (&icfg, extract_cfg_sets(&m.attrs)) {
                        (None, mc) => mc,
                        (Some((ip, ineg)), None) => Some((ip.clone(), ineg.clone())),
                        (Some((ip, ineg)), Some((mut mp, mut mneg))) => {
                            mp.extend(ip.iter().cloned());
                            mneg.extend(ineg.iter().cloned());
                            Some((mp, mneg))
                        }
                    };
                    let prevs = methods.entry((imp.type_name.as_str(), m.name.as_str())).or_default();
                    if let Some((_, psp)) = prevs.iter().find(|(pc, _)| !cfgs_mutually_exclusive(pc, &mcfg)) {
                        diags.push(
                            Diag::error("F401", m.name_span, format!("duplicate method `{}::{}`", imp.type_name, m.name))
                                .with_secondary_label(*psp, format!("previous definition of `{}::{}` here", imp.type_name, m.name)),
                        );
                    }
                    prevs.push((mcfg, m.name_span));
                }
            }
            _ => {}
        }
    }
    diags
}

pub fn verify_program_with_options(
    prog: &Program,
    cache_dir: Option<&Path>,
    opts: VerifyOptions,
) -> Result<ProofReport, Vec<Diag>> {
    verify_selected(prog, cache_dir, opts, None)
}

/// Prove only the functions, methods (`Type::name`), theorems and spec functions in `names`, and
/// the spec functions that they use. They can use the contracts of the other items, which are NOT
/// proved here: a good result is not a proof of the program.
pub fn verify_only(
    prog: &Program,
    cache_dir: Option<&Path>,
    opts: VerifyOptions,
    names: &[String],
) -> Result<ProofReport, Vec<Diag>> {
    verify_selected(prog, cache_dir, opts, Some(names))
}

/// One item of the program that has something to prove.
#[derive(Clone, Copy)]
enum JobKind<'a> {
    Theorem(&'a TheoremDecl),
    /// A function with no proof: only check that its `requires` can be true.
    Requires(&'a FnDecl, Option<&'a str>),
    Fn(&'a FnDecl, Option<&'a str>),
}

struct Job<'a> {
    kind: JobKind<'a>,
    qname: String,
    /// Position of the item in the program.
    pos: usize,
}

impl Job<'_> {
    fn root<'r>(&'r self, sccs: &'r BTreeMap<String, BTreeSet<String>>, none: &'r BTreeSet<String>) -> Root<'r> {
        match self.kind {
            JobKind::Theorem(t) => Root::Theorem(t),
            JobKind::Requires(f, _) => Root::Requires { f, qname: &self.qname },
            JobKind::Fn(f, _) => {
                Root::Fn { f, qname: &self.qname, rec_scc: sccs.get(&self.qname).unwrap_or(none) }
            }
        }
    }

    fn requires(&self) -> (&[Expr], Span) {
        match self.kind {
            JobKind::Theorem(t) => (&t.requires, t.name_span),
            JobKind::Requires(f, _) | JobKind::Fn(f, _) => (&f.requires, f.name_span),
        }
    }

    /// An estimate for the order of the jobs: the longest source first.
    fn cost(&self) -> usize {
        match self.kind {
            JobKind::Theorem(t) => t.span.end.saturating_sub(t.span.start),
            JobKind::Requires(f, _) => f.requires.len() * 16,
            JobKind::Fn(f, _) => f.span.end.saturating_sub(f.span.start),
        }
    }
}

/// `foo` also selects its generic instances, `foo$g$u64$e`.
fn selects(name: &str, qname: &str) -> bool {
    qname == name || qname.strip_prefix(name).is_some_and(|rest| rest.starts_with('$'))
}

#[derive(Default)]
struct JobOut {
    record: Option<ProofRecord>,
    traces: Vec<trace::VcTrace>,
    warnings: Vec<Diag>,
    diags: Vec<Diag>,
}

fn verify_selected(
    prog: &Program,
    cache_dir: Option<&Path>,
    opts: VerifyOptions,
    only: Option<&[String]>,
) -> Result<ProofReport, Vec<Diag>> {
    let dup_diags = check_no_duplicate_defs(prog);
    if !dup_diags.is_empty() {
        return Err(dup_diags);
    }

    // Bind every used verified generic function to its concrete monomorphized instantiations
    // (`foo$g$u64$e`, `foo$g$u8$e`, ...) while keeping uninstantiated generic verified templates
    // (such as `lower_bound<T>` in standalone `std/sort.fl`) for parametric verification.
    let (mono_prog, proven_generic_instances) = vcg::monomorphize_verified_generics(prog)?;
    let prog: &Program = mono_prog.as_ref();

    let mut specs: BTreeMap<String, &FnDecl> = BTreeMap::new();
    let mut all_fns: BTreeMap<String, &FnDecl> = BTreeMap::new();
    let mut structs: BTreeMap<String, &StructDecl> = BTreeMap::new();
    let mut enums: BTreeMap<String, &EnumDecl> = BTreeMap::new();
    let mut methods: BTreeMap<(String, String), &FnDecl> = BTreeMap::new();
    let mut const_decls: BTreeMap<String, &ConstDecl> = BTreeMap::new();
    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                if f.is_spec {
                    specs.insert(f.name.clone(), f);
                } else {
                    all_fns.insert(f.name.clone(), f);
                }
            }
            Item::Struct(s) => {
                structs.insert(s.name.clone(), s);
            }
            Item::Enum(e) => {
                enums.insert(e.name.clone(), e);
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    if !m.is_spec {
                        methods.insert((imp.type_name.clone(), m.name.clone()), m);
                    }
                }
            }
            Item::Const(c) => {
                const_decls.insert(c.name.clone(), c);
            }
            _ => {}
        }
    }
    let consts = vcg::eval_program_consts(prog);

    let mut traces = Vec::new();
    let mut diags = Vec::new();
    let mut warnings = Vec::new();
    let workers = opts.max_workers.unwrap_or_else(proof_worker_count).clamp(1, 32);

    // Every theorem, function and method with something to prove, in the order of the program.
    let mut jobs: Vec<Job<'_>> = Vec::new();
    for (pos, item) in prog.items.iter().enumerate() {
        match item {
            Item::Theorem(t) => jobs.push(Job { kind: JobKind::Theorem(t), qname: t.name.clone(), pos }),
            Item::Fn(f) => {
                if let Some(kind) = fn_job(f, None) {
                    jobs.push(Job { kind, qname: f.name.clone(), pos });
                }
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    if let Some(kind) = fn_job(m, Some(&imp.type_name)) {
                        let qname = format!("{}::{}", imp.type_name, m.name);
                        jobs.push(Job { kind, qname, pos });
                    }
                }
            }
            _ => {}
        }
    }
    let all_provable = jobs.iter().filter(|j| !matches!(j.kind, JobKind::Requires(..))).count();
    if let Some(names) = only {
        for name in names {
            if !jobs.iter().any(|j| selects(name, &j.qname)) && !specs.contains_key(name) {
                diags.push(Diag::error(
                    "F401",
                    Span::default(),
                    format!("no theorem, spec fn, or function with a contract has the name `{name}`"),
                ));
            }
        }
        if !diags.is_empty() {
            return Err(diags);
        }
    }

    // Validate all `spec fn` declarations under strict contract, termination (`decreases`),
    // and overflow/bounds-safety rules; reject any direct/mutual recursion reachable from
    // verified functions, and track (or reject under `--strict-termination`) unproven termination dependencies.
    let cg = vcg::verify_callgraph_and_termination(
        prog,
        &specs,
        &all_fns,
        &methods,
        opts.strict_termination,
        &mut diags,
    );
    let cg_diags = std::mem::take(&mut diags);
    let none = BTreeSet::new();
    let index = DepIndex::new(prog, &specs, &all_fns, &structs, &enums, &methods, &const_decls, &consts);

    // The statement of each theorem, for the proofs that use it. A statement cannot use a theorem,
    // and a proof can use only the theorems before it, so the order of this work is not important.
    let theorem_jobs: Vec<usize> =
        (0..jobs.len()).filter(|&i| matches!(jobs[i].kind, JobKind::Theorem(_))).collect();
    let mut first_theorem: BTreeMap<&str, usize> = BTreeMap::new();
    for &i in &theorem_jobs {
        first_theorem.entry(&jobs[i].qname).or_insert(i);
    }
    let chosen: Vec<usize> = (0..jobs.len())
        .filter(|&i| only.is_none_or(|names| names.iter().any(|n| selects(n, &jobs[i].qname))))
        .collect();
    let closures: Vec<Closure> = cache::run_parallel(
        chosen.len(),
        workers,
        |_| 0,
        |k| {
            let job = &jobs[chosen[k]];
            index.closure(job.root(&cg.recursive_sccs, &none), job.pos)
        },
    );

    let needed_specs: Option<BTreeSet<String>> = only.map(|names| {
        let mut need: BTreeSet<String> = BTreeSet::new();
        for c in &closures {
            need.extend(c.names("spec").cloned());
        }
        for name in names {
            if let Some(f) = specs.get(name) {
                need.insert(name.clone());
                need.extend(index.closure(Root::Spec(f), 0).names("spec").cloned());
            }
        }
        need
    });
    let mut spec_times = Vec::new();
    let verified_specs = vcg::verify_spec_decls(
        &specs,
        &consts,
        &vcg::SpecRun { opts, workers, deps: &index, cache_dir, only: needed_specs.as_ref() },
        &mut traces,
        &mut diags,
        &mut warnings,
        &mut spec_times,
    );
    diags.extend(cg_diags);

    let needed_theorems: BTreeSet<&str> =
        closures.iter().flat_map(|c| &c.theorems).map(String::as_str).collect();
    let stated: Vec<usize> = theorem_jobs
        .iter()
        .copied()
        .filter(|i| chosen.binary_search(i).is_ok() || needed_theorems.contains(jobs[*i].qname.as_str()))
        .collect();
    let statements = cache::run_parallel(
        stated.len(),
        workers,
        |_| 0,
        |k| {
            let job = &jobs[stated[k]];
            let JobKind::Theorem(t) = job.kind else { unreachable!("only theorems are stated") };
            if first_theorem[t.name.as_str()] != stated[k] {
                return Err(Diag::error(
                    "F401",
                    t.name_span,
                    format!("duplicate theorem/lemma name `{}`", t.name),
                ));
            }
            let c = index.closure(Root::Theorem(t), job.pos);
            vcg::extract_theorem_signature(
                t,
                &c.part("spec", &verified_specs),
                &c.part("enum", &enums),
                &c.part("const", &consts),
                &BTreeMap::new(),
            )
        },
    );
    let mut theorems: BTreeMap<String, vcg::VerifiedTheorem> = BTreeMap::new();
    let mut statement_of: BTreeMap<usize, Result<TheoremText, Diag>> = BTreeMap::new();
    for (&i, s) in stated.iter().zip(statements) {
        let text = s.map(|(vt, requires, ensures, signature)| {
            theorems.insert(vt.name.clone(), vt);
            TheoremText { requires, ensures, signature }
        });
        statement_of.insert(i, text);
    }

    let run_job = |k: usize| -> JobOut {
        let t0 = std::time::Instant::now();
        let (job, c) = (&jobs[chosen[k]], &closures[k]);
        let mut out = JobOut::default();
        let text = match statement_of.get(&chosen[k]) {
            Some(Err(d)) => {
                out.diags.push(d.clone());
                return out;
            }
            Some(Ok(text)) => Some(text),
            None => None,
        };
        // The prover gets only the declarations that are in the hash.
        let specs_c = c.part("spec", &specs);
        let verified_specs = c.part("spec", &verified_specs);
        let fns_c = c.part("fn", &all_fns);
        let structs_c = c.part("struct", &structs);
        let enums_c = c.part("enum", &enums);
        let methods_c = c.methods(&methods);
        let consts_c = c.part("const", &consts);
        let theorems_c: BTreeMap<String, vcg::VerifiedTheorem> =
            c.theorems.iter().filter_map(|n| theorems.get(n).map(|t| (n.clone(), t.clone()))).collect();

        // A trace must have the steps of each proof, and the cache does not keep them.
        let hit = if opts.emit_trace { None } else { cache::load(cache_dir, &c.hash) };
        let unproven = cg.unproven_deps_by_fn.get(&job.qname).cloned().unwrap_or_default();
        if let Some(e) = hit {
            let (reqs, name_span) = job.requires();
            out.warnings =
                e.warnings.into_iter().map(|w| vcg::requires_warning(w, name_span, reqs)).collect();
            let (kind, signature, requires, ensures, loops) = match job.kind {
                JobKind::Requires(..) => return out,
                JobKind::Theorem(t) => {
                    let text = text.expect("each chosen theorem has a statement");
                    let kind = if t.is_lemma { ProofItemKind::Lemma } else { ProofItemKind::Theorem };
                    (kind, text.signature.clone(), text.requires.clone(), text.ensures.clone(), Vec::new())
                }
                JobKind::Fn(f, self_ty) => {
                    let (reqs, enss, loops) = vcg::summarize_fn_contracts(
                        f, &verified_specs, &structs_c, &enums_c, &methods_c, &consts_c, &theorems_c,
                    );
                    let signature = match self_ty {
                        Some(ty) => vcg::format_method_signature(ty, f),
                        None => vcg::format_fn_signature(f),
                    };
                    (ProofItemKind::Function, signature, reqs, enss, loops)
                }
            };
            out.record = Some(ProofRecord {
                kind,
                fn_name: job.qname.clone(),
                signature,
                requires,
                ensures,
                loops,
                lemmas_used: e.lemmas,
                unproven_termination_deps: unproven,
                sorry_count: 0,
                content_hash: c.hash.clone(),
                cache_hit: true,
                obligations: e.obligations,
                time: t0.elapsed(),
            });
            return out;
        }

        let run = |opts: VerifyOptions, explain: bool, out: &mut JobOut| match job.kind {
            JobKind::Theorem(t) => vcg::verify_theorem(
                t,
                &verified_specs,
                &enums_c,
                &consts_c,
                &theorems_c,
                opts,
                explain,
                c.hash.clone(),
                &mut out.traces,
                &mut out.warnings,
            )
            .map(|(_, rec)| Some(rec)),
            JobKind::Requires(f, self_ty) => {
                vcg::verify_unverified_fn_requires(
                    f,
                    self_ty,
                    &verified_specs,
                    &fns_c,
                    &structs_c,
                    &enums_c,
                    &methods_c,
                    &consts_c,
                    &theorems_c,
                    &mut out.diags,
                    &mut out.warnings,
                );
                Ok(None)
            }
            JobKind::Fn(f, self_ty) => vcg::verify_fn_vcg(
                f,
                self_ty,
                &specs_c,
                &verified_specs,
                &fns_c,
                &structs_c,
                &enums_c,
                &methods_c,
                &consts_c,
                &theorems_c,
                cg.recursive_sccs.get(&job.qname).unwrap_or(&none),
                opts,
                explain,
                c.hash.clone(),
                &mut out.traces,
                &mut out.warnings,
            )
            .map(Some),
        };
        vcg::start_item();
        let mut res = run(opts, false, &mut out);
        // Look at the failure again, to find the part that failed and an example.
        if matches!(&res, Err(d) if d.code == "F401" && d.message.contains(" failed: ")) {
            let again = VerifyOptions { emit_trace: false, ..opts };
            if let Some(d) = vcg::second_look(|| run(again, true, &mut Default::default())) {
                res = Err(d);
            }
        }
        match res {
            Ok(rec) => out.record = rec,
            Err(d) => out.diags.push(d),
        }
        if let Some(rec) = &mut out.record {
            rec.time = t0.elapsed();
            if let JobKind::Fn(..) = job.kind {
                rec.unproven_termination_deps = unproven;
            }
        }
        if out.diags.is_empty() && out.record.as_ref().is_none_or(|r| r.sorry_count == 0) {
            let (obligations, lemmas) = out
                .record
                .as_ref()
                .map(|r| (r.obligations.clone(), r.lemmas_used.clone()))
                .unwrap_or_default();
            let warnings = out.warnings.iter().map(|w| w.message.clone()).collect();
            cache::store(cache_dir, &c.hash, &cache::Entry { obligations, lemmas, warnings });
        }
        out
    };

    let mut records = Vec::new();
    for out in cache::run_parallel(chosen.len(), workers, |k| jobs[chosen[k]].cost(), run_job) {
        records.extend(out.record);
        traces.extend(out.traces);
        warnings.extend(out.warnings);
        diags.extend(out.diags);
    }

    // P1.4: Enforce `requires` at unverified call sites and `@export` boundaries.
    if only.is_none() {
        vcg::verify_unverified_callers_and_exports(prog, &all_fns, &structs, &methods, &specs, &consts, &mut diags);
    }

    if !diags.is_empty() {
        return Err(diags);
    }
    Ok(ProofReport {
        kernel_version: KERNEL_VERSION.to_string(),
        sorry_count: records.iter().map(|r| r.sorry_count).sum(),
        not_proved: all_provable - records.len(),
        records,
        traces,
        warnings,
        proven_generic_instances,
        spec_times,
    })
}

/// The statement of a theorem, as text.
struct TheoremText {
    requires: Vec<String>,
    ensures: Vec<String>,
    signature: String,
}

/// What there is to prove about a function, if anything.
fn fn_job<'a>(f: &'a FnDecl, self_ty: Option<&'a str>) -> Option<JobKind<'a>> {
    if f.is_spec {
        None
    } else if !f.ensures.is_empty() || f.proof.is_some() {
        Some(JobKind::Fn(f, self_ty))
    } else if !f.requires.is_empty() || f.decreases.is_some() {
        Some(JobKind::Requires(f, self_ty))
    } else {
        None
    }
}

pub(crate) fn proof_worker_count() -> usize {
    if let Ok(v) = std::env::var("FLINT_PROOF_JOBS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            return n.clamp(1, 32);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 24))
        .unwrap_or(4)
}

static ACTIVE_PROOF_WORKERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(crate) struct ActiveWorkerGuard(usize);

impl ActiveWorkerGuard {
    pub(crate) fn new(count: usize) -> Self {
        if count > 0 {
            ACTIVE_PROOF_WORKERS.fetch_add(count, std::sync::atomic::Ordering::AcqRel);
        }
        Self(count)
    }

    /// Claim up to `want` idle worker slots below `proof_worker_count()`, never oversubscribing.
    pub(crate) fn try_claim_idle(want: usize) -> Self {
        if want == 0 {
            return Self(0);
        }
        let cap = proof_worker_count();
        loop {
            let cur = ACTIVE_PROOF_WORKERS.load(std::sync::atomic::Ordering::Acquire);
            let avail = cap.saturating_sub(cur);
            let take = want.min(avail);
            if take == 0 {
                return Self(0);
            }
            if ACTIVE_PROOF_WORKERS
                .compare_exchange(
                    cur,
                    cur + take,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Relaxed,
                )
                .is_ok()
            {
                return Self(take);
            }
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.0
    }
}

impl Drop for ActiveWorkerGuard {
    fn drop(&mut self) {
        if self.0 > 0 {
            ACTIVE_PROOF_WORKERS.fetch_sub(self.0, std::sync::atomic::Ordering::AcqRel);
        }
    }
}
