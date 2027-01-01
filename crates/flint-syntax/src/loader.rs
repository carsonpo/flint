//! Multi-file module & package loader supporting:
//! - `use "std/bytes.fl"` (resolved via `$FLINT_STD` or `<repo>/std/`)
//! - `use "pkg:<name>/<path>"` (resolved via `[packages]` in nearest `flint.toml`)
//! - `use "./relative.fl"` and qualified `use "./relative.fl" as alias`
//! - `@cfg(...)` conditional compilation filtering across items, `use`, and `impl` methods
//! - `@embed_bytes("rel/path")` and `@embed_str("rel/path")` relative to the declaring `.fl` file

use crate::ast::*;
use crate::parser::parse_with_offset;
use flint_core::{Diag, Sha256, SourceMap, Span, TargetConfig};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Check whether an item's `@cfg(...)` attributes all match the active cfg flag set.
pub fn attrs_match_cfg(attrs: &[Attr], active: &BTreeSet<String>) -> bool {
    for a in attrs {
        if a.name == "cfg" {
            for arg in &a.args {
                if let Some(neg) = arg.strip_prefix('!') {
                    if active.contains(neg) {
                        return false;
                    }
                } else if !active.contains(arg) {
                    return false;
                }
            }
        }
    }
    true
}

/// Filter all `@cfg(...)`-disabled items (and `impl` methods) out of a parsed `Program`,
/// stripping satisfied `@cfg` attributes so downstream passes never re-filter user `--cfg` flags.
pub fn filter_cfg_program(prog: Program, active: &BTreeSet<String>) -> Program {
    let strip_cfg = |attrs: &mut Vec<Attr>| attrs.retain(|a| a.name != "cfg");
    let mut items = Vec::with_capacity(prog.items.len());
    for item in prog.items {
        match item {
            Item::Use { mut attrs, path, alias, span } => {
                if !attrs_match_cfg(&attrs, active) {
                    continue;
                }
                strip_cfg(&mut attrs);
                items.push(Item::Use { attrs, path, alias, span });
            }
            Item::Link(mut l) => {
                if !attrs_match_cfg(&l.attrs, active) {
                    continue;
                }
                strip_cfg(&mut l.attrs);
                items.push(Item::Link(l));
            }
            Item::Fn(mut f) => {
                if !attrs_match_cfg(&f.attrs, active) {
                    continue;
                }
                strip_cfg(&mut f.attrs);
                items.push(Item::Fn(f));
            }
            Item::Theorem(t) => {
                items.push(Item::Theorem(t));
            }
            Item::ExternFn(mut ef) => {
                if !attrs_match_cfg(&ef.attrs, active) {
                    continue;
                }
                strip_cfg(&mut ef.attrs);
                items.push(Item::ExternFn(ef));
            }
            Item::Struct(mut s) => {
                if !attrs_match_cfg(&s.attrs, active) {
                    continue;
                }
                strip_cfg(&mut s.attrs);
                items.push(Item::Struct(s));
            }
            Item::Enum(mut e) => {
                if !attrs_match_cfg(&e.attrs, active) {
                    continue;
                }
                strip_cfg(&mut e.attrs);
                items.push(Item::Enum(e));
            }
            Item::Const(mut c) => {
                if !attrs_match_cfg(&c.attrs, active) {
                    continue;
                }
                strip_cfg(&mut c.attrs);
                items.push(Item::Const(c));
            }
            Item::Test(mut t) => {
                if !attrs_match_cfg(&t.attrs, active) {
                    continue;
                }
                strip_cfg(&mut t.attrs);
                items.push(Item::Test(t));
            }
            Item::Impl(mut imp) => {
                if !attrs_match_cfg(&imp.attrs, active) {
                    continue;
                }
                strip_cfg(&mut imp.attrs);
                imp.methods.retain(|m| attrs_match_cfg(&m.attrs, active));
                for m in &mut imp.methods {
                    strip_cfg(&mut m.attrs);
                }
                items.push(Item::Impl(imp));
            }
        }
    }
    Program { items }
}

/// Parse `entry_file` and recursively resolve all `use "..."` imports in topological order.
pub fn load_program(entry_file: &Path, std_dir: Option<&Path>) -> Result<Program, Diag> {
    let (prog, _, _) = load_program_with_fingerprint(entry_file, std_dir)?;
    Ok(prog)
}

/// Parse `entry_file` and all transitive `use "..."` imports, also returning the ordered list of
/// canonical source/asset file paths and a deterministic SHA-256 fingerprint over all loaded bytes.
pub fn load_program_with_fingerprint(
    entry_file: &Path,
    std_dir: Option<&Path>,
) -> Result<(Program, Vec<PathBuf>, String), Diag> {
    load_program_with_options(entry_file, std_dir, TargetConfig::default_host(), &[])
}

/// Per-file parsed metadata returned by [`load_program_with_overlay`] for IDE / LSP tooling.
#[derive(Debug, Clone)]
pub struct LoadedFile {
    pub path: PathBuf,
    pub source: String,
    pub base_offset: usize,
    pub program: Program,
}

/// Result of loading a Flint program with an optional in-memory editor overlay map.
#[derive(Debug, Clone)]
pub struct LoadedWorkspace {
    pub entry_path: PathBuf,
    pub program: Program,
    /// Unmangled parsed AST of every loaded file (imported files + entry file).
    pub files: Vec<LoadedFile>,
    /// Direct `use` imports from the entry file: `(use_span, resolved_path, optional_alias)`.
    pub entry_imports: Vec<(Span, PathBuf, Option<String>)>,
    /// Disjoint virtual-offset [`SourceMap`] covering every loaded file.
    pub source_map: SourceMap,
}

/// Full result of [`load_program_with_map`] including the merged `Program`, dependency list,
/// source fingerprint, optional incremental module metadata, and multi-file [`SourceMap`].
#[derive(Debug, Clone)]
pub struct LoadedProgram {
    pub program: Program,
    pub dep_paths: Vec<PathBuf>,
    pub fingerprint: String,
    pub module_metas: Vec<LoadedModuleMeta>,
    pub source_map: SourceMap,
}

/// Loader failure carrying both the diagnostic and the partial [`SourceMap`] populated so far,
/// so parse/import errors in imported modules render with exact file/line/snippet attribution.
#[derive(Debug, Clone)]
pub struct LoadError {
    pub diag: Diag,
    pub source_map: SourceMap,
}

fn normalize_path(path: &Path) -> PathBuf {
    if let Ok(c) = std::fs::canonicalize(path) {
        return c;
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        if let Ok(cp) = std::fs::canonicalize(parent) {
            return cp.join(name);
        }
    }
    path.to_path_buf()
}

/// Load a Flint program using in-memory editor buffers (`overlays`) for unsaved files,
/// falling back to disk for unopened `use` dependencies.
pub fn load_program_with_overlay(
    entry_file: &Path,
    entry_src: &str,
    overlays: &BTreeMap<PathBuf, String>,
    target: TargetConfig,
    extra_cfgs: &[String],
) -> Result<LoadedWorkspace, Diag> {
    load_program_with_overlay_map(entry_file, entry_src, overlays, target, extra_cfgs)
        .map_err(|e| e.diag)
}

/// Like [`load_program_with_overlay`], but returns [`LoadError`] containing the partial
/// [`SourceMap`] on error so imported parse/import diagnostics resolve to their exact file.
pub fn load_program_with_overlay_map(
    entry_file: &Path,
    entry_src: &str,
    overlays: &BTreeMap<PathBuf, String>,
    target: TargetConfig,
    extra_cfgs: &[String],
) -> Result<LoadedWorkspace, Box<LoadError>> {
    let entry_path = normalize_path(entry_file);
    let mut norm_overlays: BTreeMap<PathBuf, String> = BTreeMap::new();
    for (k, v) in overlays {
        norm_overlays.insert(normalize_path(k), v.clone());
    }
    norm_overlays.insert(entry_path.clone(), entry_src.to_string());

    let std_root = discover_std_dir(&entry_path, None);
    let packages = discover_packages(&entry_path);
    let active_cfgs = target.active_cfgs(extra_cfgs);

    let mut ctx = LoaderCtx {
        std_root: std_root.as_deref(),
        packages: &packages,
        active_cfgs: &active_cfgs,
        overlays: Some(&norm_overlays),
        entry_path: Some(entry_path.clone()),
        entry_display_path: None,
        loaded_prefixes: BTreeMap::new(),
        preset_prefixes: None,
        active_stack: BTreeSet::new(),
        next_mod_id: 0,
        out: Vec::new(),
        loaded_files: Vec::new(),
        parsed_files: Some(Vec::new()),
        entry_imports: Vec::new(),
        preparsed: BTreeMap::new(),
        module_metas: None,
        source_map: SourceMap::new(),
    };
    if let Err(diag) = load_rec(&entry_path, None, &mut ctx) {
        return Err(Box::new(LoadError {
            diag,
            source_map: ctx.source_map,
        }));
    }

    Ok(LoadedWorkspace {
        entry_path,
        program: Program { items: ctx.out },
        files: ctx.parsed_files.unwrap_or_default(),
        entry_imports: ctx.entry_imports,
        source_map: ctx.source_map,
    })
}

/// Per-file metadata recorded during `load_program_with_meta` for incremental builds.
#[derive(Debug, Clone)]
pub struct LoadedModuleMeta {
    pub path: PathBuf,
    pub self_prefix: Option<String>,
    pub sha256: String,
    pub embeds: Vec<(PathBuf, String)>,
    pub parsed_program: Program,
}

/// Strip `Span { start: N, end: M }` byte offsets from a `Debug` string so interface hashes
/// remain stable when line numbers / byte offsets shift due to private body edits.
fn hash_debug_span_free(h: &mut Sha256, dbg: &str) {
    let bytes = dbg.as_bytes();
    let needle = b"Span { start: ";
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(needle) {
            h.update(b"Span{}");
            i += needle.len();
            while i < bytes.len() && bytes[i] != b'}' {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let start = i;
            i += 1;
            while i < bytes.len() && !bytes[i..].starts_with(needle) {
                i += 1;
            }
            h.update(&bytes[start..i]);
        }
    }
}

fn hash_type_expr(h: &mut Sha256, te: &TypeExpr) {
    match te {
        TypeExpr::Named(n) => {
            h.update(b"N:");
            h.update(n.as_bytes());
            h.update(b";");
        }
        TypeExpr::Slice(inner) => {
            h.update(b"Sl[");
            hash_type_expr(h, inner);
            h.update(b"]");
        }
        TypeExpr::Buf(inner) => {
            h.update(b"Bf[");
            hash_type_expr(h, inner);
            h.update(b"]");
        }
        TypeExpr::Box(inner) => {
            h.update(b"Bx[");
            hash_type_expr(h, inner);
            h.update(b"]");
        }
        TypeExpr::Array(inner, n) => {
            h.update(b"Ar[");
            h.update(&(*n as u64).to_le_bytes());
            hash_type_expr(h, inner);
            h.update(b"]");
        }
        TypeExpr::Generic { name, args } => {
            h.update(b"G:");
            h.update(name.as_bytes());
            h.update(b"<");
            for a in args {
                hash_type_expr(h, a);
            }
            h.update(b">");
        }
        TypeExpr::FnPtr { params, ret, is_extern_c } => {
            h.update(if *is_extern_c { b"EF(" } else { b"FP(" });
            for p in params {
                hash_type_expr(h, p);
            }
            h.update(b")->");
            hash_type_expr(h, ret);
        }
        TypeExpr::Refined { base, lo, hi, inclusive } => {
            h.update(b"Rf:");
            h.update(base.as_bytes());
            h.update(&lo.to_le_bytes());
            h.update(&hi.to_le_bytes());
            h.update(&[u8::from(*inclusive)]);
        }
    }
}

fn hash_attrs(h: &mut Sha256, attrs: &[Attr]) {
    h.update(&(attrs.len() as u32).to_le_bytes());
    for a in attrs {
        h.update(a.name.as_bytes());
        h.update(b"(");
        for arg in &a.args {
            h.update(arg.as_bytes());
            h.update(b",");
        }
        h.update(b")");
    }
}

fn hash_fn_sig(h: &mut Sha256, f: &FnDecl) {
    hash_attrs(h, &f.attrs);
    h.update(&[
        u8::from(f.is_pub),
        u8::from(f.is_spec),
        u8::from(f.is_extern_c),
    ]);
    h.update(f.name.as_bytes());
    h.update(b"<");
    for tp in &f.type_params {
        h.update(tp.as_bytes());
        h.update(b",");
    }
    h.update(b">(");
    for p in &f.params {
        let m = match p.mode {
            ParamMode::Borrow => 0u8,
            ParamMode::Inout => 1u8,
            ParamMode::Move => 2u8,
        };
        h.update(&[m]);
        h.update(p.name.as_bytes());
        h.update(b":");
        hash_type_expr(h, &p.ty);
    }
    h.update(b")->");
    hash_type_expr(h, &f.ret_ty);
    h.update(b"{");
    for e in &f.effects {
        h.update(e.as_bytes());
        h.update(b",");
    }
    h.update(b"}");
}

/// Compute a span-independent SHA-256 digest of a module's externally visible interface:
/// `use` imports, `pub` types/consts/signatures, `@link`/`extern` decls, generic templates,
/// `@inline` bodies, and any functions listed in `inlined_outside` (qualified names).
pub fn compute_module_interface_hash(
    prog: &Program,
    self_prefix: Option<&str>,
    inlined_outside: &BTreeSet<String>,
) -> String {
    let mut h = Sha256::new();
    h.update(b"flint-iface-v1\0");
    for item in &prog.items {
        match item {
            Item::Use { attrs, path, alias, .. } => {
                h.update(b"USE:");
                hash_attrs(&mut h, attrs);
                h.update(path.as_bytes());
                h.update(b":");
                if let Some(a) = alias {
                    h.update(a.as_bytes());
                }
                h.update(b"\n");
            }
            Item::Link(l) => {
                h.update(b"LINK:");
                hash_attrs(&mut h, &l.attrs);
                h.update(&[match l.kind {
                    LinkKind::Framework => 1u8,
                    LinkKind::Lib => 2u8,
                }]);
                h.update(l.name.as_bytes());
                h.update(b"\n");
            }
            Item::ExternFn(ef) => {
                h.update(b"EXT:");
                hash_attrs(&mut h, &ef.attrs);
                h.update(ef.name.as_bytes());
                h.update(b":");
                h.update(ef.import_module.as_bytes());
                h.update(b":");
                h.update(ef.import_name.as_bytes());
                if let Some(lib) = &ef.link_lib {
                    h.update(b"@");
                    h.update(lib.as_bytes());
                }
                for p in &ef.params {
                    hash_type_expr(&mut h, &p.ty);
                }
                hash_type_expr(&mut h, &ef.ret_ty);
                for e in &ef.effects {
                    h.update(e.as_bytes());
                }
                h.update(b"\n");
            }
            Item::Struct(s) if s.is_pub || !s.type_params.is_empty() => {
                h.update(b"STRUCT:");
                hash_attrs(&mut h, &s.attrs);
                h.update(&[u8::from(s.is_linear), u8::from(s.is_pub)]);
                h.update(s.name.as_bytes());
                for tp in &s.type_params {
                    h.update(tp.as_bytes());
                    h.update(b",");
                }
                for (fname, fty, _) in &s.fields {
                    h.update(fname.as_bytes());
                    h.update(b":");
                    hash_type_expr(&mut h, fty);
                }
                h.update(b"\n");
            }
            Item::Enum(e) if e.is_pub || !e.type_params.is_empty() => {
                h.update(b"ENUM:");
                hash_attrs(&mut h, &e.attrs);
                h.update(&[u8::from(e.is_pub)]);
                h.update(e.name.as_bytes());
                for tp in &e.type_params {
                    h.update(tp.as_bytes());
                    h.update(b",");
                }
                for v in &e.variants {
                    h.update(v.name.as_bytes());
                    h.update(b"(");
                    for pty in &v.payloads {
                        hash_type_expr(&mut h, pty);
                    }
                    h.update(b")");
                }
                h.update(b"\n");
            }
            Item::Const(c) if c.is_pub => {
                h.update(b"CONST:");
                hash_attrs(&mut h, &c.attrs);
                h.update(c.name.as_bytes());
                hash_type_expr(&mut h, &c.ty);
                hash_debug_span_free(&mut h, &format!("{:?}", c.value));
                h.update(b"\n");
            }
            Item::Fn(f) => {
                let qname = qualify_name(self_prefix, &f.name);
                let is_inline = f.attrs.iter().any(|a| a.name == "inline");
                let is_export = f.attrs.iter().any(|a| a.name == "export");
                let needs_body = !f.type_params.is_empty()
                    || is_inline
                    || f.is_spec
                    || inlined_outside.contains(&qname);
                if f.is_pub || is_export || f.is_extern_c || needs_body {
                    h.update(b"FN:");
                    hash_fn_sig(&mut h, f);
                    if needs_body {
                        h.update(b"BODY:");
                        hash_debug_span_free(&mut h, &format!("{:?}", f.body));
                    }
                    h.update(b"\n");
                }
            }
            Item::Impl(imp) => {
                let is_generic_impl = !imp.type_params.is_empty() || !imp.type_args.is_empty();
                h.update(b"IMPL:");
                hash_attrs(&mut h, &imp.attrs);
                h.update(imp.type_name.as_bytes());
                for tp in &imp.type_params {
                    h.update(tp.as_bytes());
                    h.update(b",");
                }
                for ta in &imp.type_args {
                    hash_type_expr(&mut h, ta);
                }
                let qtype = qualify_name(self_prefix, &imp.type_name);
                for m in &imp.methods {
                    let mangled = flint_core::mangle_method_name(&qtype, &m.name);
                    let is_inline = m.attrs.iter().any(|a| a.name == "inline");
                    let needs_body = is_generic_impl
                        || !m.type_params.is_empty()
                        || is_inline
                        || m.is_spec
                        || inlined_outside.contains(&mangled);
                    if m.is_pub || m.name == "drop" || needs_body {
                        h.update(b"M:");
                        hash_fn_sig(&mut h, m);
                        if needs_body {
                            h.update(b"BODY:");
                            hash_debug_span_free(&mut h, &format!("{:?}", m.body));
                        }
                    }
                }
                h.update(b"\n");
            }
            Item::Theorem(th) => {
                h.update(b"THM:");
                h.update(th.name.as_bytes());
                hash_debug_span_free(&mut h, &format!("{th:?}"));
                h.update(b"\n");
            }
            _ => {}
        }
    }
    let digest = h.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

/// Full module loader supporting target + user `--cfg` flags, qualified imports, and `@embed_*`.
pub fn load_program_with_options(
    entry_file: &Path,
    std_dir: Option<&Path>,
    target: TargetConfig,
    extra_cfgs: &[String],
) -> Result<(Program, Vec<PathBuf>, String), Diag> {
    let (prog, paths, fp, _) =
        load_program_with_meta(entry_file, std_dir, target, extra_cfgs, false)?;
    Ok((prog, paths, fp))
}

/// Full module loader that optionally also returns per-file [`LoadedModuleMeta`] for incremental builds.
pub fn load_program_with_meta(
    entry_file: &Path,
    std_dir: Option<&Path>,
    target: TargetConfig,
    extra_cfgs: &[String],
    record_module_meta: bool,
) -> Result<(Program, Vec<PathBuf>, String, Vec<LoadedModuleMeta>), Diag> {
    load_program_with_map(entry_file, std_dir, target, extra_cfgs, record_module_meta)
        .map(|lp| (lp.program, lp.dep_paths, lp.fingerprint, lp.module_metas))
        .map_err(|e| e.diag)
}

/// Full module loader returning a multi-file [`SourceMap`] on both success and failure.
pub fn load_program_with_map(
    entry_file: &Path,
    std_dir: Option<&Path>,
    target: TargetConfig,
    extra_cfgs: &[String],
    record_module_meta: bool,
) -> Result<LoadedProgram, Box<LoadError>> {
    let canonical_entry = std::fs::canonicalize(entry_file).map_err(|e| {
        Box::new(LoadError {
            diag: Diag::error(
                "F102",
                Span::default(),
                format!("cannot open `{}`: {e}", entry_file.display()),
            ),
            source_map: SourceMap::new(),
        })
    })?;
    let std_root = discover_std_dir(&canonical_entry, std_dir);
    let packages = discover_packages(&canonical_entry);
    let active_cfgs = target.active_cfgs(extra_cfgs);

    let mut ctx = LoaderCtx {
        std_root: std_root.as_deref(),
        packages: &packages,
        active_cfgs: &active_cfgs,
        overlays: None,
        entry_path: None,
        entry_display_path: Some((
            canonical_entry.clone(),
            entry_file.to_string_lossy().into_owned(),
        )),
        loaded_prefixes: BTreeMap::new(),
        preset_prefixes: None,
        active_stack: BTreeSet::new(),
        next_mod_id: 0,
        out: Vec::new(),
        loaded_files: Vec::new(),
        parsed_files: None,
        entry_imports: Vec::new(),
        preparsed: BTreeMap::new(),
        module_metas: if record_module_meta { Some(Vec::new()) } else { None },
        source_map: SourceMap::new(),
    };
    if let Err(diag) = load_rec(&canonical_entry, None, &mut ctx) {
        return Err(Box::new(LoadError {
            diag,
            source_map: ctx.source_map,
        }));
    }

    let mut hasher = Sha256::new();
    hasher.update(b"flint-src-v1\0");
    let mut paths = Vec::with_capacity(ctx.loaded_files.len());
    for (p, bytes) in ctx.loaded_files {
        let ps = p.to_string_lossy();
        hasher.update(ps.as_bytes());
        hasher.update(&[0]);
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
        paths.push(p);
    }
    let digest = hasher.finalize();
    let mut fp = String::with_capacity(64);
    for b in digest {
        fp.push_str(&format!("{b:02x}"));
    }
    Ok(LoadedProgram {
        program: Program { items: ctx.out },
        dep_paths: paths,
        fingerprint: fp,
        module_metas: ctx.module_metas.unwrap_or_default(),
        source_map: ctx.source_map,
    })
}

/// Load a single qualified module (and its own transitive imports) using its exact original
/// `self_prefix` and pre-assigned prefixes for any sibling qualified modules.
pub fn load_single_module_with_prefixes(
    entry_root_for_std: &Path,
    target_file: &Path,
    self_prefix: &str,
    known_prefixes: &BTreeMap<PathBuf, Option<String>>,
    std_dir: Option<&Path>,
    target: TargetConfig,
    extra_cfgs: &[String],
) -> Result<(Program, String), Diag> {
    load_single_module_with_prefixes_and_map(
        entry_root_for_std,
        target_file,
        self_prefix,
        known_prefixes,
        std_dir,
        target,
        extra_cfgs,
    )
    .map(|(p, sha, _)| (p, sha))
    .map_err(|e| e.diag)
}

/// Like [`load_single_module_with_prefixes`], also returning the multi-file [`SourceMap`].
pub fn load_single_module_with_prefixes_and_map(
    entry_root_for_std: &Path,
    target_file: &Path,
    self_prefix: &str,
    known_prefixes: &BTreeMap<PathBuf, Option<String>>,
    std_dir: Option<&Path>,
    target: TargetConfig,
    extra_cfgs: &[String],
) -> Result<(Program, String, SourceMap), Box<LoadError>> {
    let canonical_target = std::fs::canonicalize(target_file).map_err(|e| {
        Box::new(LoadError {
            diag: Diag::error(
                "F102",
                Span::default(),
                format!("cannot open `{}`: {e}", target_file.display()),
            ),
            source_map: SourceMap::new(),
        })
    })?;
    let std_root = discover_std_dir(entry_root_for_std, std_dir);
    let packages = discover_packages(entry_root_for_std);
    let active_cfgs = target.active_cfgs(extra_cfgs);

    let mut ctx = LoaderCtx {
        std_root: std_root.as_deref(),
        packages: &packages,
        active_cfgs: &active_cfgs,
        overlays: None,
        entry_path: None,
        entry_display_path: Some((
            canonical_target.clone(),
            target_file.to_string_lossy().into_owned(),
        )),
        loaded_prefixes: BTreeMap::new(),
        preset_prefixes: Some(known_prefixes),
        active_stack: BTreeSet::new(),
        next_mod_id: known_prefixes.len() + 1,
        out: Vec::new(),
        loaded_files: Vec::new(),
        parsed_files: None,
        entry_imports: Vec::new(),
        preparsed: BTreeMap::new(),
        module_metas: Some(Vec::new()),
        source_map: SourceMap::new(),
    };
    if let Err(diag) = load_rec(&canonical_target, Some(self_prefix.to_string()), &mut ctx) {
        return Err(Box::new(LoadError {
            diag,
            source_map: ctx.source_map,
        }));
    }
    let target_sha = ctx
        .module_metas
        .as_ref()
        .and_then(|ms| ms.iter().find(|m| m.path == canonical_target))
        .map(|m| m.sha256.clone())
        .unwrap_or_default();
    Ok((Program { items: ctx.out }, target_sha, ctx.source_map))
}

/// Fast zero-parse fingerprint check against a previously recorded list of transitive `.fl` & asset files.
/// Returns `Some(sha256_hex)` if every file still exists and can be read; returns `None` on any error.
pub fn fingerprint_file_list(paths: &[PathBuf]) -> Option<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"flint-src-v1\0");
    for p in paths {
        let bytes = std::fs::read(p).ok()?;
        let ps = p.to_string_lossy();
        hasher.update(ps.as_bytes());
        hasher.update(&[0]);
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    let digest = hasher.finalize();
    let mut fp = String::with_capacity(64);
    for b in digest {
        fp.push_str(&format!("{b:02x}"));
    }
    Some(fp)
}

type PreparsedEntry = Result<(usize, Program), Diag>;

struct LoaderCtx<'a> {
    std_root: Option<&'a Path>,
    packages: &'a BTreeMap<String, PathBuf>,
    active_cfgs: &'a BTreeSet<String>,
    overlays: Option<&'a BTreeMap<PathBuf, String>>,
    entry_path: Option<PathBuf>,
    entry_display_path: Option<(PathBuf, String)>,
    loaded_prefixes: BTreeMap<PathBuf, Option<String>>,
    preset_prefixes: Option<&'a BTreeMap<PathBuf, Option<String>>>,
    active_stack: BTreeSet<PathBuf>,
    next_mod_id: usize,
    out: Vec<Item>,
    loaded_files: Vec<(PathBuf, Vec<u8>)>,
    parsed_files: Option<Vec<LoadedFile>>,
    entry_imports: Vec<(Span, PathBuf, Option<String>)>,
    preparsed: BTreeMap<PathBuf, PreparsedEntry>,
    module_metas: Option<Vec<LoadedModuleMeta>>,
    source_map: SourceMap,
}

fn preparse_batch(paths: &[PathBuf], ctx: &mut LoaderCtx<'_>) {
    let mut todo: Vec<PathBuf> = Vec::new();
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    for p in paths {
        if !ctx.loaded_prefixes.contains_key(p)
            && !ctx.preparsed.contains_key(p)
            && !ctx.overlays.is_some_and(|m| m.contains_key(p))
            && seen.insert(p.clone())
        {
            todo.push(p.clone());
        }
    }
    if todo.len() < 4 {
        return;
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(todo.len());
    if threads <= 1 {
        return;
    }

    // 1. Read file bytes in parallel while preserving exact deterministic `todo` order.
    let chunk_size = todo.len().div_ceil(threads);
    let mut read_results: Vec<(PathBuf, Result<String, Diag>)> = Vec::with_capacity(todo.len());
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for chunk in todo.chunks(chunk_size) {
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for path in chunk {
                    let res = std::fs::read_to_string(path).map_err(|e| {
                        Diag::error(
                            "F102",
                            Span::default(),
                            format!("cannot read `{}`: {e}", path.display()),
                        )
                    });
                    local.push((path.clone(), res));
                }
                local
            }));
        }
        for h in handles {
            if let Ok(part) = h.join() {
                read_results.extend(part);
            }
        }
    });

    // 2. Register sources in deterministic `todo` order to assign disjoint virtual `base_offset`s.
    let mut to_parse: Vec<(PathBuf, usize, usize)> = Vec::with_capacity(read_results.len());
    for (path, res) in read_results {
        match res {
            Ok(src) => {
                let file_idx = ctx.source_map.files().len();
                let display = if ctx
                    .entry_display_path
                    .as_ref()
                    .is_some_and(|(ep, _)| ep == &path)
                {
                    ctx.entry_display_path.as_ref().unwrap().1.clone()
                } else {
                    path.to_string_lossy().into_owned()
                };
                let base_offset = ctx.source_map.add_file(display, src);
                to_parse.push((path, file_idx, base_offset));
            }
            Err(d) => {
                ctx.preparsed.insert(path, Err(d));
            }
        }
    }

    if to_parse.is_empty() {
        return;
    }

    // 3. Parse all registered files in parallel with their exact virtual `base_offset`s.
    let parse_threads = threads.min(to_parse.len());
    let parse_chunk = to_parse.len().div_ceil(parse_threads);
    let active_cfgs = ctx.active_cfgs;
    let files_slice = ctx.source_map.files();
    let mut parsed_results: Vec<(PathBuf, PreparsedEntry)> =
        Vec::with_capacity(to_parse.len());
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(parse_threads);
        for chunk in to_parse.chunks(parse_chunk) {
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for (path, file_idx, base_offset) in chunk {
                    let src = &files_slice[*file_idx].src;
                    let res = parse_with_offset(src, *base_offset)
                        .map(|prog| (*file_idx, filter_cfg_program(prog, active_cfgs)));
                    local.push((path.clone(), res));
                }
                local
            }));
        }
        for h in handles {
            if let Ok(part) = h.join() {
                parsed_results.extend(part);
            }
        }
    });
    for (p, res) in parsed_results {
        ctx.preparsed.insert(p, res);
    }
}

fn load_rec(
    file: &Path,
    self_prefix: Option<String>,
    ctx: &mut LoaderCtx<'_>,
) -> Result<Option<String>, Diag> {
    if let Some(existing) = ctx.loaded_prefixes.get(file) {
        return Ok(existing.clone());
    }
    if !ctx.active_stack.insert(file.to_path_buf()) {
        return Err(Diag::error(
            "F102",
            Span::default(),
            format!("circular `use` import involving `{}`", file.display()),
        ));
    }

    let (file_idx, prog) = if let Some(res) = ctx.preparsed.remove(file) {
        res?
    } else {
        let src = if let Some(ov) = ctx.overlays.and_then(|m| m.get(file)) {
            ov.clone()
        } else {
            std::fs::read_to_string(file).map_err(|e| {
                Diag::error("F102", Span::default(), format!("cannot read `{}`: {e}", file.display()))
            })?
        };
        let display = if ctx
            .entry_display_path
            .as_ref()
            .is_some_and(|(ep, _)| ep.as_path() == file)
        {
            ctx.entry_display_path.as_ref().unwrap().1.clone()
        } else {
            file.to_string_lossy().into_owned()
        };
        let file_idx = ctx.source_map.files().len();
        let base_offset = ctx.source_map.add_file(display, src);
        let prog = filter_cfg_program(
            parse_with_offset(&ctx.source_map.files()[file_idx].src, base_offset)?,
            ctx.active_cfgs,
        );
        (file_idx, prog)
    };
    let (src_bytes, base_offset, src_for_lsp) = {
        let sf = &ctx.source_map.files()[file_idx];
        let lsp_src = if ctx.parsed_files.is_some() {
            Some(sf.src.clone())
        } else {
            None
        };
        (sf.src.as_bytes().to_vec(), sf.base_offset, lsp_src)
    };
    let saved_parsed_for_meta = if ctx.module_metas.is_some() {
        if self_prefix.is_none() {
            // Entry & unqualified files always trigger full rebuild on edit, so no interface AST needed.
            Some(Program { items: Vec::new() })
        } else {
            let has_any_inline = prog.items.iter().any(|it| match it {
                Item::Fn(f) => f.attrs.iter().any(|a| a.name == "inline"),
                Item::Impl(imp) => imp
                    .methods
                    .iter()
                    .any(|m| m.attrs.iter().any(|a| a.name == "inline")),
                _ => false,
            });
            if has_any_inline {
                Some(prog.clone())
            } else {
                // Without `@inline`, private non-generic fns cannot be inlined across modules.
                let iface_items: Vec<Item> = prog
                    .items
                    .iter()
                    .filter(|it| match it {
                        Item::Fn(f) => {
                            f.is_pub
                                || f.is_spec
                                || f.is_extern_c
                                || !f.type_params.is_empty()
                                || f.attrs.iter().any(|a| a.name == "export")
                        }
                        Item::Struct(s) => s.is_pub || !s.type_params.is_empty(),
                        Item::Enum(e) => e.is_pub || !e.type_params.is_empty(),
                        Item::Const(c) => c.is_pub,
                        Item::Test(_) => false,
                        _ => true,
                    })
                    .cloned()
                    .collect();
                Some(Program { items: iface_items })
            }
        }
    } else {
        None
    };
    let is_entry = ctx.entry_path.as_deref() == Some(file);
    if let (Some(pf), Some(src)) = (ctx.parsed_files.as_mut(), src_for_lsp) {
        pf.push(LoadedFile {
            path: file.to_path_buf(),
            source: src,
            base_offset,
            program: prog.clone(),
        });
    }

    let parent = file.parent().unwrap_or_else(|| Path::new("."));
    // Pre-resolve direct `use` imports so large multi-file fan-outs parse in parallel.
    let mut batch_paths: Vec<PathBuf> = Vec::new();
    for item in &prog.items {
        if let Item::Use { path, span, .. } = item {
            if let Ok(target) = resolve_import(path, parent, ctx.std_root, ctx.packages, *span) {
                if let Ok(canon) = std::fs::canonicalize(&target) {
                    batch_paths.push(canon);
                }
            }
        }
    }
    if batch_paths.len() >= 4 {
        preparse_batch(&batch_paths, ctx);
    }
    let mut alias_map: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut local_items = Vec::new();
    for item in prog.items {
        match item {
            Item::Use { path, alias, span, .. } => {
                let target = resolve_import(&path, parent, ctx.std_root, ctx.packages, span)?;
                let norm_target = normalize_path(&target);
                let canon = if ctx.overlays.is_some_and(|m| m.contains_key(&norm_target)) {
                    norm_target
                } else {
                    std::fs::canonicalize(&target).map_err(|e| {
                        Diag::error(
                            "F102",
                            span,
                            format!("cannot resolve import `{path}` ({}): {e}", target.display()),
                        )
                    })?
                };
                if is_entry {
                    ctx.entry_imports.push((span, canon.clone(), alias.clone()));
                }
                if let Some(alias_name) = alias {
                    let prefix = if let Some(existing) = ctx.loaded_prefixes.get(&canon) {
                        existing.clone()
                    } else if let Some(preset) = ctx.preset_prefixes.and_then(|m| m.get(&canon)) {
                        load_rec(&canon, preset.clone(), ctx)?
                    } else {
                        let p = format!("__m{}", ctx.next_mod_id);
                        ctx.next_mod_id += 1;
                        load_rec(&canon, Some(p), ctx)?
                    };
                    alias_map.insert(alias_name, prefix);
                } else {
                    load_rec(&canon, None, ctx)?;
                }
            }
            other => local_items.push(other),
        }
    }

    // Resolve `@embed_bytes` / `@embed_str` relative to this `.fl` file's parent directory.
    let embeds_start = ctx.loaded_files.len();
    resolve_embeds_in_items(&mut local_items, parent, &mut ctx.loaded_files)?;
    let embeds_for_meta: Vec<(PathBuf, String)> = if ctx.module_metas.is_some() {
        ctx.loaded_files[embeds_start..]
            .iter()
            .map(|(ep, eb)| (ep.clone(), Sha256::hex(eb)))
            .collect()
    } else {
        Vec::new()
    };

    // Rewrite qualified references (`alias::...`) and, if this module is qualified, mangle local items.
    if !alias_map.is_empty() || self_prefix.is_some() {
        rewrite_module_items(&mut local_items, &alias_map, self_prefix.as_deref());
    }

    ctx.active_stack.remove(file);
    ctx.loaded_prefixes.insert(file.to_path_buf(), self_prefix.clone());
    if let (Some(metas), Some(parsed_prog)) = (ctx.module_metas.as_mut(), saved_parsed_for_meta) {
        metas.push(LoadedModuleMeta {
            path: file.to_path_buf(),
            self_prefix: self_prefix.clone(),
            sha256: Sha256::hex(&src_bytes),
            embeds: embeds_for_meta,
            parsed_program: parsed_prog,
        });
    }
    ctx.loaded_files.push((file.to_path_buf(), src_bytes));
    ctx.out.extend(local_items);
    Ok(self_prefix)
}

fn resolve_embeds_in_items(
    items: &mut [Item],
    base_dir: &Path,
    loaded_files: &mut Vec<(PathBuf, Vec<u8>)>,
) -> Result<(), Diag> {
    for item in items {
        match item {
            Item::Fn(f) => {
                resolve_embeds_in_block(&mut f.body, base_dir, loaded_files)?;
            }
            Item::Impl(imp) => {
                for m in &mut imp.methods {
                    resolve_embeds_in_block(&mut m.body, base_dir, loaded_files)?;
                }
            }
            Item::Const(c) => {
                resolve_embeds_in_expr(&mut c.value, base_dir, loaded_files)?;
            }
            Item::Test(t) => {
                resolve_embeds_in_block(&mut t.body, base_dir, loaded_files)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn resolve_embeds_in_block(
    blk: &mut Block,
    base_dir: &Path,
    loaded_files: &mut Vec<(PathBuf, Vec<u8>)>,
) -> Result<(), Diag> {
    for s in &mut blk.stmts {
        match s {
            Stmt::Let { init, .. } | Stmt::Expr { expr: init, .. } | Stmt::Check { cond: init, .. } => {
                resolve_embeds_in_expr(init, base_dir, loaded_files)?;
            }
            Stmt::Assign { target, value, .. } => {
                match target {
                    LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                        resolve_embeds_in_expr(index, base_dir, loaded_files)?;
                    }
                    LValue::Place(expr, _) => {
                        resolve_embeds_in_expr(expr, base_dir, loaded_files)?;
                    }
                    _ => {}
                }
                resolve_embeds_in_expr(value, base_dir, loaded_files)?;
            }
            Stmt::While { cond, body, .. } => {
                resolve_embeds_in_expr(cond, base_dir, loaded_files)?;
                resolve_embeds_in_block(body, base_dir, loaded_files)?;
            }
            Stmt::ForRange { lo, hi, body, .. } => {
                resolve_embeds_in_expr(lo, base_dir, loaded_files)?;
                resolve_embeds_in_expr(hi, base_dir, loaded_files)?;
                resolve_embeds_in_block(body, base_dir, loaded_files)?;
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                resolve_embeds_in_expr(cond, base_dir, loaded_files)?;
                resolve_embeds_in_block(then_blk, base_dir, loaded_files)?;
                if let Some(eb) = else_blk {
                    resolve_embeds_in_block(eb, base_dir, loaded_files)?;
                }
            }
            Stmt::IfLet { scrutinee, then_blk, else_blk, .. } => {
                resolve_embeds_in_expr(scrutinee, base_dir, loaded_files)?;
                resolve_embeds_in_block(then_blk, base_dir, loaded_files)?;
                if let Some(eb) = else_blk {
                    resolve_embeds_in_block(eb, base_dir, loaded_files)?;
                }
            }
            Stmt::WhileLet { scrutinee, body, .. } => {
                resolve_embeds_in_expr(scrutinee, base_dir, loaded_files)?;
                resolve_embeds_in_block(body, base_dir, loaded_files)?;
            }
            Stmt::Defer { body, .. }
            | Stmt::Scope { body, .. }
            | Stmt::Spawn { body, .. }
            | Stmt::Provide { body, .. } => {
                resolve_embeds_in_block(body, base_dir, loaded_files)?;
            }
            Stmt::Return { value: Some(v), .. } => {
                resolve_embeds_in_expr(v, base_dir, loaded_files)?;
            }
            Stmt::Return { value: None, .. }
            | Stmt::Break(_, _)
            | Stmt::Continue(_, _)
            | Stmt::Assert { .. }
            | Stmt::Witness { .. }
            | Stmt::UseLemma { .. } => {}
        }
    }
    if let Some(t) = &mut blk.tail {
        resolve_embeds_in_expr(t, base_dir, loaded_files)?;
    }
    Ok(())
}

fn resolve_embeds_in_expr(
    expr: &mut Expr,
    base_dir: &Path,
    loaded_files: &mut Vec<(PathBuf, Vec<u8>)>,
) -> Result<(), Diag> {
    let span = expr.span;
    match &mut expr.kind {
        ExprKind::Embed { path, is_str, data } => {
            if data.is_none() {
                let full = base_dir.join(&*path);
                let bytes = std::fs::read(&full).map_err(|e| {
                    Diag::error(
                        "F102",
                        span,
                        format!("cannot read embedded asset `{path}` ({}): {e}", full.display()),
                    )
                })?;
                if *is_str && std::str::from_utf8(&bytes).is_err() {
                    return Err(Diag::error(
                        "F102",
                        span,
                        format!("`@embed_str(\"{path}\")` file is not valid UTF-8"),
                    ));
                }
                let canon = std::fs::canonicalize(&full).unwrap_or(full);
                loaded_files.push((canon, bytes.clone()));
                *data = Some(bytes);
            }
        }
        ExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                resolve_embeds_in_expr(fe, base_dir, loaded_files)?;
            }
        }
        ExprKind::EnumLit { payloads, .. } => {
            for p in payloads {
                resolve_embeds_in_expr(p, base_dir, loaded_files)?;
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            resolve_embeds_in_expr(scrutinee, base_dir, loaded_files)?;
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    resolve_embeds_in_expr(g, base_dir, loaded_files)?;
                }
                resolve_embeds_in_expr(&mut arm.body, base_dir, loaded_files)?;
            }
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            resolve_embeds_in_expr(cond, base_dir, loaded_files)?;
            resolve_embeds_in_block(then_blk, base_dir, loaded_files)?;
            if let Some(eb) = else_blk {
                resolve_embeds_in_block(eb, base_dir, loaded_files)?;
            }
        }
        ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
            resolve_embeds_in_expr(scrutinee, base_dir, loaded_files)?;
            resolve_embeds_in_block(then_blk, base_dir, loaded_files)?;
            if let Some(eb) = else_blk {
                resolve_embeds_in_block(eb, base_dir, loaded_files)?;
            }
        }
        ExprKind::Tuple(elems) | ExprKind::ArrayLit(elems) => {
            for el in elems {
                resolve_embeds_in_expr(el, base_dir, loaded_files)?;
            }
        }
        ExprKind::Block(b) => resolve_embeds_in_block(b, base_dir, loaded_files)?,
        ExprKind::ArrayRepeat { val, .. }
        | ExprKind::Not(val)
        | ExprKind::Neg(val)
        | ExprKind::Deref(val)
        | ExprKind::Try(val)
        | ExprKind::Cast { expr: val, .. }
        | ExprKind::Field { base: val, .. } => {
            resolve_embeds_in_expr(val, base_dir, loaded_files)?;
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Index { base: lhs, index: rhs } => {
            resolve_embeds_in_expr(lhs, base_dir, loaded_files)?;
            resolve_embeds_in_expr(rhs, base_dir, loaded_files)?;
        }
        ExprKind::SliceRange { base, lo, hi } => {
            resolve_embeds_in_expr(base, base_dir, loaded_files)?;
            resolve_embeds_in_expr(lo, base_dir, loaded_files)?;
            resolve_embeds_in_expr(hi, base_dir, loaded_files)?;
        }
        ExprKind::Call { args, .. } => {
            for a in args {
                resolve_embeds_in_expr(&mut a.expr, base_dir, loaded_files)?;
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            resolve_embeds_in_expr(receiver, base_dir, loaded_files)?;
            for a in args {
                resolve_embeds_in_expr(&mut a.expr, base_dir, loaded_files)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn qualify_name(prefix: Option<&str>, name: &str) -> String {
    match prefix {
        Some(p) if !p.is_empty() => format!("{p}{}{name}", flint_core::QUAL_MANGLE_SEP),
        _ => name.to_string(),
    }
}

fn rewrite_module_items(
    items: &mut [Item],
    alias_map: &BTreeMap<String, Option<String>>,
    self_prefix: Option<&str>,
) {
    let mut local_types = BTreeSet::new();
    let mut local_values = BTreeSet::new();
    if self_prefix.is_some() {
        for item in items.iter() {
            match item {
                Item::Struct(s) => {
                    local_types.insert(s.name.clone());
                }
                Item::Enum(e) => {
                    local_types.insert(e.name.clone());
                }
                Item::Fn(f) => {
                    local_values.insert(f.name.clone());
                }
                Item::ExternFn(ef) => {
                    local_values.insert(ef.name.clone());
                }
                Item::Const(c) => {
                    local_values.insert(c.name.clone());
                }
                Item::Theorem(t) => {
                    local_values.insert(t.name.clone());
                }
                _ => {}
            }
        }
    }

    let rw = ModRewriter {
        alias_map,
        self_prefix,
        local_types: &local_types,
        local_values: &local_values,
    };

    for item in items.iter_mut() {
        match item {
            Item::Struct(s) => {
                if let Some(p) = self_prefix {
                    s.name = qualify_name(Some(p), &s.name);
                }
                for (_, fty, _) in &mut s.fields {
                    rw.rewrite_type(fty);
                }
            }
            Item::Enum(e) => {
                if let Some(p) = self_prefix {
                    e.name = qualify_name(Some(p), &e.name);
                }
                for v in &mut e.variants {
                    for pty in &mut v.payloads {
                        rw.rewrite_type(pty);
                    }
                }
            }
            Item::Const(c) => {
                if let Some(p) = self_prefix {
                    c.name = qualify_name(Some(p), &c.name);
                }
                rw.rewrite_type(&mut c.ty);
                rw.rewrite_expr(&mut c.value, &BTreeSet::new());
            }
            Item::ExternFn(ef) => {
                if let Some(p) = self_prefix {
                    ef.name = qualify_name(Some(p), &ef.name);
                }
                for param in &mut ef.params {
                    rw.rewrite_type(&mut param.ty);
                }
                rw.rewrite_type(&mut ef.ret_ty);
            }
            Item::Fn(f) => {
                if let Some(p) = self_prefix {
                    f.name = qualify_name(Some(p), &f.name);
                }
                rw.rewrite_fn_body_and_sig(f);
            }
            Item::Theorem(t) => {
                if let Some(p) = self_prefix {
                    t.name = qualify_name(Some(p), &t.name);
                }
                let mut bound = BTreeSet::new();
                for param in &mut t.params {
                    rw.rewrite_type(&mut param.ty);
                    bound.insert(param.name.clone());
                }
                for req in &mut t.requires {
                    rw.rewrite_expr(req, &bound);
                }
                for ens in &mut t.ensures {
                    rw.rewrite_expr(ens, &bound);
                }
                rw.rewrite_proof(&mut t.proof, &bound);
            }
            Item::Impl(imp) => {
                imp.type_name = rw.rewrite_type_name(&imp.type_name);
                for ta in &mut imp.type_args {
                    rw.rewrite_type(ta);
                }
                for m in &mut imp.methods {
                    rw.rewrite_fn_body_and_sig(m);
                }
            }
            Item::Test(t) => {
                let mut bound = BTreeSet::new();
                rw.rewrite_block(&mut t.body, &mut bound);
            }
            Item::Use { .. } | Item::Link(_) => {}
        }
    }
}

struct ModRewriter<'a> {
    alias_map: &'a BTreeMap<String, Option<String>>,
    self_prefix: Option<&'a str>,
    local_types: &'a BTreeSet<String>,
    local_values: &'a BTreeSet<String>,
}

impl<'a> ModRewriter<'a> {
    fn rewrite_type_name(&self, name: &str) -> String {
        if let Some((head, rest)) = name.split_once("::") {
            if let Some(pfx_opt) = self.alias_map.get(head) {
                return qualify_name(pfx_opt.as_deref(), rest);
            }
        }
        if self.local_types.contains(name) {
            return qualify_name(self.self_prefix, name);
        }
        name.to_string()
    }

    fn rewrite_type(&self, ty: &mut TypeExpr) {
        match ty {
            TypeExpr::Named(n) => {
                *n = self.rewrite_type_name(n);
            }
            TypeExpr::Slice(inner)
            | TypeExpr::Buf(inner)
            | TypeExpr::Box(inner)
            | TypeExpr::Array(inner, _) => {
                self.rewrite_type(inner);
            }
            TypeExpr::Generic { name, args } => {
                *name = self.rewrite_type_name(name);
                for a in args {
                    self.rewrite_type(a);
                }
            }
            TypeExpr::FnPtr { params, ret, .. } => {
                for p in params {
                    self.rewrite_type(p);
                }
                self.rewrite_type(ret);
            }
            TypeExpr::Refined { .. } => {}
        }
    }

    fn rewrite_pat(&self, pat: &mut MatchPat, bound: &mut BTreeSet<String>) {
        match pat {
            MatchPat::Variant { enum_name, type_args, binds, .. } => {
                if !enum_name.is_empty() {
                    *enum_name = self.rewrite_type_name(enum_name);
                }
                for ta in type_args {
                    self.rewrite_type(ta);
                }
                for b in binds {
                    self.rewrite_pat(b, bound);
                }
            }
            MatchPat::Tuple(pats, _) => {
                for p in pats {
                    self.rewrite_pat(p, bound);
                }
            }
            MatchPat::Bind(name, _) => {
                bound.insert(name.clone());
            }
            MatchPat::Int(_, _) | MatchPat::Bool(_, _) | MatchPat::Wildcard(_) => {}
        }
    }

    fn rewrite_fn_body_and_sig(&self, f: &mut FnDecl) {
        let mut bound = BTreeSet::new();
        for p in &mut f.params {
            self.rewrite_type(&mut p.ty);
            bound.insert(p.name.clone());
        }
        self.rewrite_type(&mut f.ret_ty);
        for req in &mut f.requires {
            self.rewrite_expr(req, &bound);
        }
        for ens in &mut f.ensures {
            self.rewrite_expr(ens, &bound);
        }
        if let Some(dec) = &mut f.decreases {
            self.rewrite_expr(dec, &bound);
        }
        if let Some(steps) = &mut f.proof {
            self.rewrite_proof(steps, &bound);
        }
        self.rewrite_block(&mut f.body, &mut bound);
    }

    /// The name of a lemma, or of the spec function after `reveal`.
    fn rewrite_lemma_name(&self, name: &mut String) {
        let (reveal, item) = match name.strip_prefix(REVEAL_PREFIX) {
            Some(item) => (REVEAL_PREFIX, item),
            None => ("", name.as_str()),
        };
        let new = match item.split_once("::") {
            Some((head, rest)) => match self.alias_map.get(head) {
                Some(prefix) => qualify_name(prefix.as_deref(), rest),
                None => return,
            },
            None if self.local_values.contains(item) => qualify_name(self.self_prefix, item),
            None => return,
        };
        *name = format!("{reveal}{new}");
    }

    fn rewrite_proof(&self, steps: &mut [ProofStep], outer_bound: &BTreeSet<String>) {
        let mut bound = outer_bound.clone();
        for step in steps {
            match step {
                ProofStep::Assert { pred, witnesses, .. } => {
                    self.rewrite_expr(pred, &bound);
                    for w in witnesses {
                        self.rewrite_expr(w, &bound);
                    }
                }
                ProofStep::Witness { expr, .. } => self.rewrite_expr(expr, &bound),
                ProofStep::UseLemma { name, args, .. } => {
                    self.rewrite_lemma_name(name);
                    for a in args {
                        self.rewrite_expr(a, &bound);
                    }
                }
                ProofStep::ByCases { cond, then_steps, else_steps, .. } => {
                    self.rewrite_expr(cond, &bound);
                    self.rewrite_proof(then_steps, &bound);
                    if let Some(e) = else_steps {
                        self.rewrite_proof(e, &bound);
                    }
                }
                ProofStep::Induction { base_steps, step_steps, .. } => {
                    self.rewrite_proof(base_steps, &bound);
                    self.rewrite_proof(step_steps, &bound);
                }
                ProofStep::Intro { var, .. } => {
                    bound.insert(var.clone());
                }
                ProofStep::Tactic(..) | ProofStep::Sorry(_) => {}
            }
        }
    }

    fn rewrite_block(&self, blk: &mut Block, outer_bound: &mut BTreeSet<String>) {
        let mut bound = outer_bound.clone();
        for s in &mut blk.stmts {
            match s {
                Stmt::Let { name, ty, init, .. } => {
                    if let Some(te) = ty {
                        self.rewrite_type(te);
                    }
                    self.rewrite_expr(init, &bound);
                    bound.insert(name.clone());
                }
                Stmt::Assign { target, value, .. } => {
                    match target {
                        LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                            self.rewrite_expr(index, &bound);
                        }
                        LValue::Place(expr, _) => {
                            self.rewrite_expr(expr, &bound);
                        }
                        _ => {}
                    }
                    self.rewrite_expr(value, &bound);
                }
                Stmt::While { cond, invariants, decreases, body, .. } => {
                    self.rewrite_expr(cond, &bound);
                    for inv in invariants {
                        self.rewrite_expr(inv, &bound);
                    }
                    if let Some(dec) = decreases {
                        self.rewrite_expr(dec, &bound);
                    }
                    self.rewrite_block(body, &mut bound);
                }
                Stmt::ForRange { var, lo, hi, invariants, body, .. } => {
                    self.rewrite_expr(lo, &bound);
                    self.rewrite_expr(hi, &bound);
                    let mut inner = bound.clone();
                    inner.insert(var.clone());
                    for inv in invariants {
                        self.rewrite_expr(inv, &inner);
                    }
                    self.rewrite_block(body, &mut inner);
                }
                Stmt::If { cond, then_blk, else_blk, .. } => {
                    self.rewrite_expr(cond, &bound);
                    self.rewrite_block(then_blk, &mut bound);
                    if let Some(eb) = else_blk {
                        self.rewrite_block(eb, &mut bound);
                    }
                }
                Stmt::IfLet { pat, scrutinee, then_blk, else_blk, .. } => {
                    self.rewrite_expr(scrutinee, &bound);
                    let mut tb = bound.clone();
                    self.rewrite_pat(pat, &mut tb);
                    self.rewrite_block(then_blk, &mut tb);
                    if let Some(eb) = else_blk {
                        self.rewrite_block(eb, &mut bound);
                    }
                }
                Stmt::WhileLet { pat, scrutinee, body, .. } => {
                    self.rewrite_expr(scrutinee, &bound);
                    let mut bb = bound.clone();
                    self.rewrite_pat(pat, &mut bb);
                    self.rewrite_block(body, &mut bb);
                }
                Stmt::Defer { body, .. }
                | Stmt::Scope { body, .. }
                | Stmt::Spawn { body, .. }
                | Stmt::Provide { body, .. } => {
                    self.rewrite_block(body, &mut bound);
                }
                Stmt::Check { cond, .. } => self.rewrite_expr(cond, &bound),
                Stmt::Assert { pred, witnesses, .. } => {
                    self.rewrite_expr(pred, &bound);
                    for w in witnesses {
                        self.rewrite_expr(w, &bound);
                    }
                }
                Stmt::Witness { exprs, .. } => {
                    for w in exprs {
                        self.rewrite_expr(w, &bound);
                    }
                }
                Stmt::UseLemma { name, args, .. } => {
                    self.rewrite_lemma_name(name);
                    for a in args {
                        self.rewrite_expr(a, &bound);
                    }
                }
                Stmt::Return { value: Some(v), .. } => self.rewrite_expr(v, &bound),
                Stmt::Return { value: None, .. } | Stmt::Break(_, _) | Stmt::Continue(_, _) => {}
                Stmt::Expr { expr, .. } => self.rewrite_expr(expr, &bound),
            }
        }
        if let Some(t) = &mut blk.tail {
            self.rewrite_expr(t, &bound);
        }
    }

    fn rewrite_expr(&self, expr: &mut Expr, bound: &BTreeSet<String>) {
        match &mut expr.kind {
            ExprKind::Var(n) => {
                if !bound.contains(n.as_str()) && self.local_values.contains(n.as_str()) {
                    *n = qualify_name(self.self_prefix, n);
                }
            }
            ExprKind::StructLit { name, type_args, fields } => {
                *name = self.rewrite_type_name(name);
                for ta in type_args {
                    self.rewrite_type(ta);
                }
                for (_, fe) in fields {
                    self.rewrite_expr(fe, bound);
                }
            }
            ExprKind::EnumLit { enum_name, type_args, variant, payloads } => {
                for ta in type_args.iter_mut() {
                    self.rewrite_type(ta);
                }
                for p in payloads.iter_mut() {
                    self.rewrite_expr(p, bound);
                }
                if payloads.is_empty() && type_args.is_empty() {
                    // Check if `alias::CONST` (2-segment qualified constant/var)
                    if let Some(pfx_opt) = self.alias_map.get(enum_name.as_str()) {
                        let resolved = qualify_name(pfx_opt.as_deref(), variant);
                        expr.kind = ExprKind::Var(resolved);
                        return;
                    }
                }
                *enum_name = self.rewrite_type_name(enum_name);
            }
            ExprKind::Match { scrutinee, arms } => {
                self.rewrite_expr(scrutinee, bound);
                for arm in arms {
                    let mut arm_bound = bound.clone();
                    self.rewrite_pat(&mut arm.pat, &mut arm_bound);
                    if let Some(g) = &mut arm.guard {
                        self.rewrite_expr(g, &arm_bound);
                    }
                    self.rewrite_expr(&mut arm.body, &arm_bound);
                }
            }
            ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
                self.rewrite_expr(scrutinee, bound);
                let mut tb = bound.clone();
                self.rewrite_pat(pat, &mut tb);
                self.rewrite_block(then_blk, &mut tb);
                if let Some(eb) = else_blk {
                    let mut ebb = bound.clone();
                    self.rewrite_block(eb, &mut ebb);
                }
            }
            ExprKind::Tuple(elems) | ExprKind::ArrayLit(elems) => {
                for el in elems {
                    self.rewrite_expr(el, bound);
                }
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                self.rewrite_expr(cond, bound);
                let mut tb = bound.clone();
                self.rewrite_block(then_blk, &mut tb);
                if let Some(eb) = else_blk {
                    let mut ebb = bound.clone();
                    self.rewrite_block(eb, &mut ebb);
                }
            }
            ExprKind::Block(b) => {
                let mut bb = bound.clone();
                self.rewrite_block(b, &mut bb);
            }
            ExprKind::ArrayRepeat { val, .. }
            | ExprKind::Not(val)
            | ExprKind::Neg(val)
            | ExprKind::Deref(val)
            | ExprKind::Try(val)
            | ExprKind::Field { base: val, .. } => {
                self.rewrite_expr(val, bound);
            }
            ExprKind::Cast { expr: inner, ty } => {
                self.rewrite_expr(inner, bound);
                self.rewrite_type(ty);
            }
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Index { base: lhs, index: rhs } => {
                self.rewrite_expr(lhs, bound);
                self.rewrite_expr(rhs, bound);
            }
            ExprKind::SliceRange { base, lo, hi } => {
                self.rewrite_expr(base, bound);
                self.rewrite_expr(lo, bound);
                self.rewrite_expr(hi, bound);
            }
            ExprKind::Forall { var, lo, hi, body, .. }
            | ExprKind::Exists { var, lo, hi, body, .. } => {
                self.rewrite_expr(lo, bound);
                self.rewrite_expr(hi, bound);
                let mut inner = bound.clone();
                inner.insert(var.clone());
                self.rewrite_expr(body, &inner);
            }
            ExprKind::Call { callee, type_args, args } => {
                for ta in type_args {
                    self.rewrite_type(ta);
                }
                for a in args {
                    self.rewrite_expr(&mut a.expr, bound);
                }
                if let Some(rest) = callee.strip_prefix("Buf<") {
                    if let Some((elem, method)) = rest.split_once(">::") {
                        let new_elem = self.rewrite_type_name(elem);
                        *callee = format!("Buf<{new_elem}>::{method}");
                        return;
                    }
                }
                if let Some((head, tail)) = callee.split_once("::") {
                    if let Some(pfx_opt) = self.alias_map.get(head) {
                        if let Some((ty_part, item_part)) = tail.split_once("::") {
                            // `alias::Type::assoc(...)` or `alias::Enum::Variant(...)`
                            let q_ty = qualify_name(pfx_opt.as_deref(), ty_part);
                            *callee = format!("{q_ty}::{item_part}");
                        } else {
                            // `alias::fn_name(...)`
                            *callee = qualify_name(pfx_opt.as_deref(), tail);
                        }
                        return;
                    }
                    if self.local_types.contains(head) {
                        let q_ty = qualify_name(self.self_prefix, head);
                        *callee = format!("{q_ty}::{tail}");
                    }
                } else if self.local_values.contains(callee.as_str()) {
                    *callee = qualify_name(self.self_prefix, callee);
                }
            }
            ExprKind::MethodCall { receiver, type_args, args, .. } => {
                self.rewrite_expr(receiver, bound);
                for ta in type_args {
                    self.rewrite_type(ta);
                }
                for a in args {
                    self.rewrite_expr(&mut a.expr, bound);
                }
            }
            _ => {}
        }
    }
}

fn resolve_import(
    spec: &str,
    importer_dir: &Path,
    std_root: Option<&Path>,
    packages: &BTreeMap<String, PathBuf>,
    span: Span,
) -> Result<PathBuf, Diag> {
    if let Some(rest) = spec.strip_prefix("std/") {
        let Some(root) = std_root else {
            return Err(Diag::error(
                "F102",
                span,
                format!("cannot locate Flint `std/` directory for `use \"{spec}\"`"),
            ));
        };
        return Ok(root.join(rest));
    }
    if let Some(rest) = spec.strip_prefix("pkg:") {
        let Some((pkg_name, rel)) = rest.split_once('/') else {
            return Err(Diag::error(
                "F102",
                span,
                format!("invalid package import `{spec}` (expected `pkg:<name>/<file.fl>`)"),
            ));
        };
        let Some(pkg_root) = packages.get(pkg_name) else {
            return Err(Diag::error(
                "F102",
                span,
                format!("unknown package `{pkg_name}` (declare it under `[packages]` in `flint.toml`)"),
            ));
        };
        return Ok(pkg_root.join(rel));
    }
    Ok(importer_dir.join(spec))
}

fn discover_std_dir(entry: &Path, explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_dir() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(env_p) = std::env::var("FLINT_STD") {
        let p = PathBuf::from(env_p);
        if p.is_dir() {
            return Some(p);
        }
    }
    let mut cur = entry.parent();
    while let Some(dir) = cur {
        let cand = dir.join("std");
        if cand.join("mem.fl").exists() {
            return Some(cand);
        }
        cur = dir.parent();
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        while let Some(dir) = cur {
            let cand = dir.join("std");
            if cand.join("mem.fl").exists() {
                return Some(cand);
            }
            cur = dir.parent();
        }
    }
    None
}

fn discover_packages(entry: &Path) -> BTreeMap<String, PathBuf> {
    let mut map = BTreeMap::new();
    let mut cur = entry.parent();
    while let Some(dir) = cur {
        let manifest = dir.join("flint.toml");
        if manifest.exists() {
            if let Ok(txt) = std::fs::read_to_string(&manifest) {
                let mut in_packages = false;
                for raw in txt.lines() {
                    let line = raw.split('#').next().unwrap_or("").trim();
                    if line.is_empty() {
                        continue;
                    }
                    if line.starts_with('[') && line.ends_with(']') {
                        in_packages = line == "[packages]";
                        continue;
                    }
                    if in_packages {
                        if let Some((k, v)) = line.split_once('=') {
                            let key = k.trim().to_string();
                            let val = v.trim().trim_matches('"');
                            map.insert(key, dir.join(val));
                        }
                    }
                }
            }
            break;
        }
        cur = dir.parent();
    }
    map
}
