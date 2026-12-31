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
pub mod logic;
pub mod omega;
pub(crate) mod omega_trace;
pub mod req_sat;
pub mod trace;
pub mod vcg;

use flint_core::{Diag, Sha256, Span};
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

fn cfg_group(flag: &str) -> Option<u8> {
    match flag {
        "macos" | "arm64" => Some(0),
        "linux" | "x86_64" => Some(1),
        "wasm32" => Some(2),
        _ => None,
    }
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
        if let Some(ga) = cfg_group(fa) {
            for fb in &b.0 {
                if let Some(gb) = cfg_group(fb) {
                    if ga != gb {
                        return true;
                    }
                }
            }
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

    let mut verified_theorems: BTreeMap<String, vcg::VerifiedTheorem> = BTreeMap::new();
    let mut theorem_fps: Vec<(String, String)> = Vec::new();
    let mut records = Vec::new();
    let mut traces = Vec::new();
    let mut diags = Vec::new();
    let mut warnings = Vec::new();
    let mut total_sorry = 0usize;

    // Validate all `spec fn` declarations under strict contract, termination (`decreases`),
    // and overflow/bounds-safety rules; reject any direct/mutual recursion reachable from
    // verified functions, and track (or reject under `--strict-termination`) unproven termination dependencies.
    let verified_specs = vcg::verify_spec_decls(&specs, &consts, opts, &mut traces, &mut diags, &mut warnings);
    let cg = vcg::verify_callgraph_and_termination(
        prog,
        &specs,
        &all_fns,
        &methods,
        opts.strict_termination,
        &mut diags,
    );
    let unproven_term_deps = cg.unproven_deps_by_fn;
    let recursive_sccs = cg.recursive_sccs;
    let empty_scc: BTreeSet<String> = BTreeSet::new();

    // Precompute the shared program-wide context digest once instead of O(N^2) per verified fn.
    let prog_ctx_digest = compute_prog_context_digest(
        &all_fns,
        &structs,
        &enums,
        &methods,
        &specs,
        &const_decls,
        &consts,
    );

    enum SlotOut {
        Done {
            records: Vec<ProofRecord>,
            traces: Vec<trace::VcTrace>,
            warnings: Vec<Diag>,
            diags: Vec<Diag>,
            sorry: usize,
        },
        Pending,
    }

    enum FnJob<'a> {
        Theorem {
            slot: usize,
            t: &'a TheoremDecl,
            hash: String,
            theorems: std::sync::Arc<BTreeMap<String, vcg::VerifiedTheorem>>,
        },
        UnverifiedReq {
            slot: usize,
            f: &'a FnDecl,
            self_ty: Option<&'a str>,
            theorems: std::sync::Arc<BTreeMap<String, vcg::VerifiedTheorem>>,
        },
        Verified {
            slot: usize,
            f: &'a FnDecl,
            self_ty: Option<&'a str>,
            qname: String,
            hash: String,
            theorems: std::sync::Arc<BTreeMap<String, vcg::VerifiedTheorem>>,
        },
    }

    let mut slots: Vec<SlotOut> = Vec::new();
    let mut jobs: Vec<FnJob<'_>> = Vec::new();
    let mut cur_theorems = std::sync::Arc::new(BTreeMap::<String, vcg::VerifiedTheorem>::new());

    for item in &prog.items {
        match item {
            Item::Theorem(t) => {
                if verified_theorems.contains_key(&t.name) {
                    slots.push(SlotOut::Done {
                        records: Vec::new(),
                        traces: Vec::new(),
                        warnings: Vec::new(),
                        diags: vec![Diag::error(
                            "F401",
                            t.name_span,
                            format!("duplicate theorem/lemma name `{}`", t.name),
                        )],
                        sorry: 0,
                    });
                    continue;
                }

                let mut h = Sha256::new();
                hash_str(&mut h, KERNEL_VERSION);
                hash_str(&mut h, flint_core::COMPILER_FINGERPRINT);
                hash_str(&mut h, &t.canonical_fingerprint());
                h.update(&prog_ctx_digest);
                hash_len(&mut h, specs.len());
                for (sname, sf) in &specs {
                    hash_str(&mut h, sname);
                    hash_str(&mut h, &sf.canonical_fingerprint());
                }
                hash_len(&mut h, theorem_fps.len());
                for (tname, tfp) in &theorem_fps {
                    hash_str(&mut h, tname);
                    hash_str(&mut h, tfp);
                }
                let hash = Sha256::hex(&h.finalize());

                match vcg::extract_theorem_signature(t, &verified_specs, &enums, &consts, &verified_theorems)
                {
                    Err(d) => {
                        slots.push(SlotOut::Done {
                            records: Vec::new(),
                            traces: Vec::new(),
                            warnings: Vec::new(),
                            diags: vec![d],
                            sorry: 0,
                        });
                    }
                    Ok((vt, req_strs, ens_strs, sig_str)) => {
                        let prior_theorems = std::sync::Arc::clone(&cur_theorems);
                        theorem_fps.push((t.name.clone(), t.canonical_fingerprint()));
                        verified_theorems.insert(t.name.clone(), vt);
                        cur_theorems = std::sync::Arc::new(verified_theorems.clone());

                        if !opts.allow_sorry && !opts.emit_trace {
                            if let Some(dir) = cache_dir {
                                let marker = dir.join(format!("{hash}.ok"));
                                if marker.exists() {
                                    let obs = std::fs::read_to_string(&marker)
                                        .unwrap_or_default()
                                        .lines()
                                        .map(|s| s.to_string())
                                        .collect();
                                    slots.push(SlotOut::Done {
                                        records: vec![ProofRecord {
                                            kind: if t.is_lemma {
                                                ProofItemKind::Lemma
                                            } else {
                                                ProofItemKind::Theorem
                                            },
                                            fn_name: t.name.clone(),
                                            signature: sig_str,
                                            requires: req_strs,
                                            ensures: ens_strs,
                                            loops: Vec::new(),
                                            lemmas_used: Vec::new(),
                                            unproven_termination_deps: Vec::new(),
                                            sorry_count: 0,
                                            content_hash: hash,
                                            cache_hit: true,
                                            obligations: obs,
                                        }],
                                        traces: Vec::new(),
                                        warnings: Vec::new(),
                                        diags: Vec::new(),
                                        sorry: 0,
                                    });
                                    continue;
                                }
                            }
                        }

                        let slot = slots.len();
                        slots.push(SlotOut::Pending);
                        jobs.push(FnJob::Theorem {
                            slot,
                            t,
                            hash,
                            theorems: prior_theorems,
                        });
                    }
                }
            }

            Item::Fn(f) => {
                if f.is_spec {
                    continue;
                }
                if f.ensures.is_empty() && f.proof.is_none() {
                    if !f.requires.is_empty() || f.decreases.is_some() {
                        let slot = slots.len();
                        slots.push(SlotOut::Pending);
                        jobs.push(FnJob::UnverifiedReq {
                            slot,
                            f,
                            self_ty: None,
                            theorems: std::sync::Arc::clone(&cur_theorems),
                        });
                    }
                    continue;
                }

                let fn_scc = recursive_sccs.get(&f.name).unwrap_or(&empty_scc);
                let hash = hash_fn_item_fast(f, &f.name, fn_scc, &prog_ctx_digest, &theorem_fps);

                if !opts.allow_sorry && !opts.emit_trace {
                    if let Some(dir) = cache_dir {
                        let marker = dir.join(format!("{hash}.ok"));
                        if marker.exists() {
                            let obs = std::fs::read_to_string(&marker)
                                .unwrap_or_default()
                                .lines()
                                .map(|s| s.to_string())
                                .collect();
                            let (reqs, enss, loops) = vcg::summarize_fn_contracts(
                                f,
                                &verified_specs,
                                &structs,
                                &enums,
                                &methods,
                                &consts,
                                &verified_theorems,
                            );
                            slots.push(SlotOut::Done {
                                records: vec![ProofRecord {
                                    kind: ProofItemKind::Function,
                                    fn_name: f.name.clone(),
                                    signature: vcg::format_fn_signature(f),
                                    requires: reqs,
                                    ensures: enss,
                                    loops,
                                    lemmas_used: Vec::new(),
                                    unproven_termination_deps: unproven_term_deps
                                        .get(&f.name)
                                        .cloned()
                                        .unwrap_or_default(),
                                    sorry_count: 0,
                                    content_hash: hash,
                                    cache_hit: true,
                                    obligations: obs,
                                }],
                                traces: Vec::new(),
                                warnings: Vec::new(),
                                diags: Vec::new(),
                                sorry: 0,
                            });
                            continue;
                        }
                    }
                }

                let slot = slots.len();
                slots.push(SlotOut::Pending);
                jobs.push(FnJob::Verified {
                    slot,
                    f,
                    self_ty: None,
                    qname: f.name.clone(),
                    hash,
                    theorems: std::sync::Arc::clone(&cur_theorems),
                });
            }

            Item::Impl(imp) => {
                for m in &imp.methods {
                    if m.is_spec {
                        continue;
                    }
                    if m.ensures.is_empty() && m.proof.is_none() {
                        if !m.requires.is_empty() || m.decreases.is_some() {
                            let slot = slots.len();
                            slots.push(SlotOut::Pending);
                            jobs.push(FnJob::UnverifiedReq {
                                slot,
                                f: m,
                                self_ty: Some(&imp.type_name),
                                theorems: std::sync::Arc::clone(&cur_theorems),
                            });
                        }
                        continue;
                    }
                    let qname = format!("{}::{}", imp.type_name, m.name);
                    let m_scc = recursive_sccs.get(&qname).unwrap_or(&empty_scc);
                    let hash = hash_fn_item_fast(m, &qname, m_scc, &prog_ctx_digest, &theorem_fps);

                    if !opts.allow_sorry && !opts.emit_trace {
                        if let Some(dir) = cache_dir {
                            let marker = dir.join(format!("{hash}.ok"));
                            if marker.exists() {
                                let obs = std::fs::read_to_string(&marker)
                                    .unwrap_or_default()
                                    .lines()
                                    .map(|s| s.to_string())
                                    .collect();
                                let (reqs, enss, loops) = vcg::summarize_fn_contracts(
                                    m,
                                    &verified_specs,
                                    &structs,
                                    &enums,
                                    &methods,
                                    &consts,
                                    &verified_theorems,
                                );
                                slots.push(SlotOut::Done {
                                    records: vec![ProofRecord {
                                        kind: ProofItemKind::Function,
                                        fn_name: qname.clone(),
                                        signature: vcg::format_method_signature(&imp.type_name, m),
                                        requires: reqs,
                                        ensures: enss,
                                        loops,
                                        lemmas_used: Vec::new(),
                                        unproven_termination_deps: unproven_term_deps
                                            .get(&qname)
                                            .cloned()
                                            .unwrap_or_default(),
                                        sorry_count: 0,
                                        content_hash: hash,
                                        cache_hit: true,
                                        obligations: obs,
                                    }],
                                    traces: Vec::new(),
                                    warnings: Vec::new(),
                                    diags: Vec::new(),
                                    sorry: 0,
                                });
                                continue;
                            }
                        }
                    }

                    let slot = slots.len();
                    slots.push(SlotOut::Pending);
                    jobs.push(FnJob::Verified {
                        slot,
                        f: m,
                        self_ty: Some(&imp.type_name),
                        qname,
                        hash,
                        theorems: std::sync::Arc::clone(&cur_theorems),
                    });
                }
            }

            _ => {}
        }
    }

    let run_job = |job: &FnJob<'_>| -> (usize, SlotOut) {
        match job {
            FnJob::Theorem { slot, t, hash, theorems } => {
                let mut s_records = Vec::new();
                let mut s_traces = Vec::new();
                let mut s_warnings = Vec::new();
                let mut s_diags = Vec::new();
                let mut s_sorry = 0usize;
                match vcg::verify_theorem(
                    t,
                    &verified_specs,
                    &enums,
                    &consts,
                    theorems.as_ref(),
                    opts,
                    hash.clone(),
                    &mut s_traces,
                    &mut s_warnings,
                ) {
                    Ok((_vt, rec)) => {
                        s_sorry += rec.sorry_count;
                        if rec.sorry_count == 0 && s_warnings.is_empty() {
                            if let Some(dir) = cache_dir {
                                let _ = std::fs::create_dir_all(dir);
                                let marker = dir.join(format!("{hash}.ok"));
                                let _ = std::fs::write(marker, rec.obligations.join("\n"));
                            }
                        }
                        s_records.push(rec);
                    }
                    Err(d) => s_diags.push(d),
                }
                (
                    *slot,
                    SlotOut::Done {
                        records: s_records,
                        traces: s_traces,
                        warnings: s_warnings,
                        diags: s_diags,
                        sorry: s_sorry,
                    },
                )
            }
            FnJob::UnverifiedReq { slot, f, self_ty, theorems } => {
                let mut s_diags = Vec::new();
                let mut s_warnings = Vec::new();
                vcg::verify_unverified_fn_requires(
                    f,
                    *self_ty,
                    &verified_specs,
                    &all_fns,
                    &structs,
                    &enums,
                    &methods,
                    &consts,
                    theorems.as_ref(),
                    &mut s_diags,
                    &mut s_warnings,
                );
                (
                    *slot,
                    SlotOut::Done {
                        records: Vec::new(),
                        traces: Vec::new(),
                        warnings: s_warnings,
                        diags: s_diags,
                        sorry: 0,
                    },
                )
            }
            FnJob::Verified { slot, f, self_ty, qname, hash, theorems } => {
                let fn_scc = recursive_sccs.get(qname).unwrap_or(&empty_scc);
                let mut s_records = Vec::new();
                let mut s_traces = Vec::new();
                let mut s_warnings = Vec::new();
                let mut s_diags = Vec::new();
                let mut s_sorry = 0usize;
                match vcg::verify_fn_vcg(
                    f,
                    *self_ty,
                    &specs,
                    &verified_specs,
                    &all_fns,
                    &structs,
                    &enums,
                    &methods,
                    &consts,
                    theorems.as_ref(),
                    fn_scc,
                    opts,
                    hash.clone(),
                    &mut s_traces,
                    &mut s_warnings,
                ) {
                    Ok(mut rec) => {
                        rec.unproven_termination_deps = unproven_term_deps
                            .get(&rec.fn_name)
                            .cloned()
                            .unwrap_or_default();
                        s_sorry += rec.sorry_count;
                        if rec.sorry_count == 0 && s_warnings.is_empty() {
                            if let Some(dir) = cache_dir {
                                let _ = std::fs::create_dir_all(dir);
                                let marker = dir.join(format!("{hash}.ok"));
                                let _ = std::fs::write(marker, rec.obligations.join("\n"));
                            }
                        }
                        s_records.push(rec);
                    }
                    Err(d) => s_diags.push(d),
                }
                (
                    *slot,
                    SlotOut::Done {
                        records: s_records,
                        traces: s_traces,
                        warnings: s_warnings,
                        diags: s_diags,
                        sorry: s_sorry,
                    },
                )
            }
        }
    };

    let workers = opts
        .max_workers
        .unwrap_or_else(proof_worker_count)
        .clamp(1, 32)
        .min(jobs.len());
    if workers <= 1 {
        for job in &jobs {
            let (slot, out) = run_job(job);
            slots[slot] = out;
        }
    } else {
        // Schedule heaviest items first (LPT) so large functions/theorems start at t=0
        // and don't add tail latency; results are placed back into `slots[slot]` in exact order.
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&idx| {
            let est: usize = match &jobs[idx] {
                FnJob::Verified { f, .. } => f.span.end.saturating_sub(f.span.start),
                FnJob::Theorem { t, .. } => t.span.end.saturating_sub(t.span.start),
                FnJob::UnverifiedReq { f, .. } => f.requires.len() * 16,
            };
            std::cmp::Reverse(est)
        });
        let next_job = std::sync::atomic::AtomicUsize::new(0);
        let done_pairs: std::sync::Mutex<Vec<(usize, SlotOut)>> =
            std::sync::Mutex::new(Vec::with_capacity(jobs.len()));
        std::thread::scope(|s| {
            for _ in 0..workers {
                let jobs_ref = &jobs;
                let order_ref = &order;
                let next_ref = &next_job;
                let done_ref = &done_pairs;
                let run_ref = &run_job;
                s.spawn(move || {
                    let _guard = ActiveWorkerGuard::new(1);
                    let mut local = Vec::new();
                    loop {
                        let k = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= order_ref.len() {
                            break;
                        }
                        local.push(run_ref(&jobs_ref[order_ref[k]]));
                    }
                    done_ref.lock().unwrap().extend(local);
                });
            }
        });
        for (slot, out) in done_pairs.into_inner().unwrap() {
            slots[slot] = out;
        }
    }

    for slot_out in slots {
        if let SlotOut::Done {
            records: sr,
            traces: st,
            warnings: sw,
            diags: sd,
            sorry: ss,
        } = slot_out
        {
            records.extend(sr);
            traces.extend(st);
            warnings.extend(sw);
            diags.extend(sd);
            total_sorry += ss;
        }
    }

    // P1.4: Enforce `requires` at unverified call sites and `@export` boundaries.
    vcg::verify_unverified_callers_and_exports(prog, &all_fns, &structs, &methods, &specs, &consts, &mut diags);

    if !diags.is_empty() {
        return Err(diags);
    }
    Ok(ProofReport {
        kernel_version: KERNEL_VERSION.to_string(),
        records,
        sorry_count: total_sorry,
        traces,
        warnings,
        proven_generic_instances,
    })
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

#[inline]
fn hash_len(h: &mut Sha256, n: usize) {
    h.update(&(n as u64).to_le_bytes());
}

#[inline]
fn hash_str(h: &mut Sha256, s: &str) {
    hash_len(h, s.len());
    h.update(s.as_bytes());
}

fn hash_type_expr(h: &mut Sha256, ty: &TypeExpr) {
    match ty {
        TypeExpr::Named(n) => {
            h.update(b"N");
            hash_str(h, n);
        }
        TypeExpr::Refined { base, lo, hi, inclusive } => {
            h.update(b"R");
            hash_str(h, base);
            h.update(&lo.to_le_bytes());
            h.update(&hi.to_le_bytes());
            h.update(&[u8::from(*inclusive)]);
        }
        TypeExpr::Slice(inner) => {
            h.update(b"S");
            hash_type_expr(h, inner);
        }
        TypeExpr::Buf(inner) => {
            h.update(b"B");
            hash_type_expr(h, inner);
        }
        TypeExpr::Box(inner) => {
            h.update(b"X");
            hash_type_expr(h, inner);
        }
        TypeExpr::Array(inner, n) => {
            h.update(b"A");
            hash_len(h, *n);
            hash_type_expr(h, inner);
        }
        TypeExpr::Generic { name, args } => {
            h.update(b"G");
            hash_str(h, name);
            hash_len(h, args.len());
            for a in args {
                hash_type_expr(h, a);
            }
        }
        TypeExpr::FnPtr { params, ret, is_extern_c } => {
            h.update(if *is_extern_c { b"C" } else { b"F" });
            hash_len(h, params.len());
            for p in params {
                hash_type_expr(h, p);
            }
            hash_type_expr(h, ret);
        }
    }
}

fn hash_fn_contract_sig(h: &mut Sha256, ff: &FnDecl) {
    hash_len(h, ff.type_params.len());
    for tp in &ff.type_params {
        hash_str(h, tp);
    }
    hash_len(h, ff.params.len());
    for p in &ff.params {
        let mode_tag: u8 = match p.mode {
            flint_syntax::ParamMode::Borrow => 0,
            flint_syntax::ParamMode::Inout => 1,
            flint_syntax::ParamMode::Move => 2,
        };
        h.update(&[mode_tag]);
        hash_str(h, &p.name);
        hash_type_expr(h, &p.ty);
    }
    hash_type_expr(h, &ff.ret_ty);
    hash_len(h, ff.requires.len());
    for r in &ff.requires {
        hash_str(h, &format!("{r:?}"));
    }
    hash_len(h, ff.ensures.len());
    for e in &ff.ensures {
        hash_str(h, &format!("{e:?}"));
    }
    match &ff.decreases {
        None => h.update(&[0]),
        Some(d) => {
            h.update(&[1]);
            hash_str(h, &format!("{d:?}"));
        }
    }
    h.update(&[u8::from(ff.proof.is_some())]);
}

fn compute_prog_context_digest(
    all_fns: &BTreeMap<String, &FnDecl>,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    specs: &BTreeMap<String, &FnDecl>,
    const_decls: &BTreeMap<String, &ConstDecl>,
    consts: &BTreeMap<String, vcg::ConstVal>,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"FNS");
    let fn_count = all_fns
        .values()
        .filter(|ff| !ff.requires.is_empty() || !ff.ensures.is_empty() || ff.decreases.is_some() || ff.proof.is_some())
        .count();
    hash_len(&mut h, fn_count);
    for (fname, ff) in all_fns {
        if !ff.requires.is_empty() || !ff.ensures.is_empty() || ff.decreases.is_some() || ff.proof.is_some() {
            hash_str(&mut h, fname);
            hash_fn_contract_sig(&mut h, ff);
        }
    }
    h.update(b"STRUCTS");
    hash_len(&mut h, structs.len());
    for (st, sd) in structs {
        hash_str(&mut h, st);
        h.update(&[u8::from(sd.is_linear)]);
        hash_len(&mut h, sd.type_params.len());
        for tp in &sd.type_params {
            hash_str(&mut h, tp);
        }
        hash_len(&mut h, sd.fields.len());
        for (fname, fty, _) in &sd.fields {
            hash_str(&mut h, fname);
            hash_type_expr(&mut h, fty);
        }
    }
    h.update(b"ENUMS");
    hash_len(&mut h, enums.len());
    for (en, ed) in enums {
        hash_str(&mut h, en);
        hash_len(&mut h, ed.type_params.len());
        for tp in &ed.type_params {
            hash_str(&mut h, tp);
        }
        hash_len(&mut h, ed.variants.len());
        for v in &ed.variants {
            hash_str(&mut h, &v.name);
            hash_len(&mut h, v.payloads.len());
            for pt in &v.payloads {
                hash_type_expr(&mut h, pt);
            }
        }
    }
    h.update(b"METHODS");
    let method_count = methods
        .values()
        .filter(|mf| !mf.requires.is_empty() || !mf.ensures.is_empty() || mf.decreases.is_some() || mf.proof.is_some())
        .count();
    hash_len(&mut h, method_count);
    for ((st, mn), mf) in methods {
        if !mf.requires.is_empty() || !mf.ensures.is_empty() || mf.decreases.is_some() || mf.proof.is_some() {
            hash_str(&mut h, st);
            hash_str(&mut h, mn);
            hash_fn_contract_sig(&mut h, mf);
        }
    }
    h.update(b"SPECS");
    hash_len(&mut h, specs.len());
    for (sname, sf) in specs {
        hash_str(&mut h, sname);
        hash_str(&mut h, &sf.canonical_fingerprint());
    }
    h.update(b"CONSTS");
    hash_len(&mut h, const_decls.len());
    for (cname, cd) in const_decls {
        hash_str(&mut h, cname);
        hash_type_expr(&mut h, &cd.ty);
        hash_str(&mut h, &format!("{:?}", cd.value));
        if let Some(cv) = consts.get(cname) {
            h.update(&[1]);
            hash_str(&mut h, cv.ty.as_str());
            hash_str(&mut h, &cv.val.to_decimal());
        } else {
            h.update(&[0]);
        }
    }
    h.finalize()
}

fn hash_fn_item_fast(
    f: &FnDecl,
    display_name: &str,
    rec_scc: &BTreeSet<String>,
    prog_ctx_digest: &[u8; 32],
    theorem_fps: &[(String, String)],
) -> String {
    let mut h = Sha256::new();
    hash_str(&mut h, KERNEL_VERSION);
    hash_str(&mut h, "reqsat-v1:enum-v1:rec-v1:gen-v1:const-v1:digest-v3");
    hash_str(&mut h, flint_core::COMPILER_FINGERPRINT);
    hash_str(&mut h, display_name);
    hash_str(&mut h, &f.canonical_fingerprint());
    hash_len(&mut h, rec_scc.len());
    for m in rec_scc {
        hash_str(&mut h, m);
    }
    h.update(prog_ctx_digest);
    hash_len(&mut h, theorem_fps.len());
    for (tname, tfp) in theorem_fps {
        hash_str(&mut h, tname);
        hash_str(&mut h, tfp);
    }
    Sha256::hex(&h.finalize())
}

#[cfg(test)]
mod digest_tests {
    use super::*;

    fn prog_digest(src: &str) -> [u8; 32] {
        let prog = flint_syntax::parse(src).expect("parse test program");
        let mut all_fns: BTreeMap<String, &FnDecl> = BTreeMap::new();
        let mut structs: BTreeMap<String, &StructDecl> = BTreeMap::new();
        let mut enums: BTreeMap<String, &EnumDecl> = BTreeMap::new();
        let mut methods: BTreeMap<(String, String), &FnDecl> = BTreeMap::new();
        let mut specs: BTreeMap<String, &FnDecl> = BTreeMap::new();
        let mut const_decls: BTreeMap<String, &ConstDecl> = BTreeMap::new();
        for item in &prog.items {
            match item {
                Item::Fn(f) if f.is_spec => {
                    specs.insert(f.name.clone(), f);
                }
                Item::Fn(f) => {
                    all_fns.insert(f.name.clone(), f);
                }
                Item::Struct(s) => {
                    structs.insert(s.name.clone(), s);
                }
                Item::Enum(e) => {
                    enums.insert(e.name.clone(), e);
                }
                Item::Impl(imp) => {
                    for m in &imp.methods {
                        methods.insert((imp.type_name.clone(), m.name.clone()), m);
                    }
                }
                Item::Const(c) => {
                    const_decls.insert(c.name.clone(), c);
                }
                _ => {}
            }
        }
        let consts = vcg::eval_program_consts(&prog);
        compute_prog_context_digest(&all_fns, &structs, &enums, &methods, &specs, &const_decls, &consts)
    }

    #[test]
    fn context_digest_invalidates_on_const_changes() {
        let c1 = prog_digest("const LIMIT: u64 = 100");
        let c2 = prog_digest("const LIMIT: u64 = 200");
        assert_ne!(c1, c2, "changing a const value must invalidate prog_ctx_digest");

        let c3 = prog_digest("const LIMIT: u32 = 100");
        assert_ne!(c1, c3, "changing a const type must invalidate prog_ctx_digest");

        let c4 = prog_digest("const LIMIT2: u64 = 100");
        assert_ne!(c1, c4, "changing a const name must invalidate prog_ctx_digest");
    }

    #[test]
    fn context_digest_distinguishes_prefix_ambiguous_structs_and_enums() {
        // Classic audit collision: `{ a: A, bc: u8 }` vs `{ a: Ab, c: u8 }`
        let d1 = prog_digest("struct S { a: A, bc: u8 }");
        let d2 = prog_digest("struct S { a: Ab, c: u8 }");
        assert_ne!(d1, d2, "struct field/type boundary must not collide");

        // Struct name + field name boundary: `struct S { ab: u8 }` vs `struct Sa { b: u8 }`
        let d3 = prog_digest("struct S { ab: u8 }");
        let d4 = prog_digest("struct Sa { b: u8 }");
        assert_ne!(d3, d4, "struct name / field name boundary must not collide");

        // Two structs split differently: `struct A { x: u8 } struct B { y: u8 }` vs `struct A { x: u8, B: u8 }`
        let d5 = prog_digest("struct A { x: u8 }\nstruct B { y: u8 }");
        let d6 = prog_digest("struct A { x: u8, B: u8 }\nstruct C { y: u8 }");
        assert_ne!(d5, d6, "struct counts and field counts must be length-prefixed");

        // Enum variant name / payload type boundary:
        let e1 = prog_digest("enum E { A(u8), Bc(u64) }");
        let e2 = prog_digest("enum E { Ab(u8), C(u64) }");
        assert_ne!(e1, e2, "enum variant names must not collide");

        let e3 = prog_digest("enum E { V(A, Bc) }");
        let e4 = prog_digest("enum E { V(Ab, C) }");
        assert_ne!(e3, e4, "enum payload type names must not collide");

        let e5 = prog_digest("enum E { A(u8), B }");
        let e6 = prog_digest("enum Ea { B(u8) }");
        assert_ne!(e5, e6, "enum name / variant boundary must not collide");
    }
}
