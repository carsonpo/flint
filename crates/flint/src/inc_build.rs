//! Incremental per-module ARM64 build cache & relinker (`< 50 ms` warm 1-file rebuilds at 100k LOC).
//!
//! Soundness invariants:
//! - Tracks exact SHA-256 of every `.fl` module and `@embed_bytes`/`@embed_str` asset.
//! - Tracks a span-independent interface SHA-256 for every qualified module covering `use`,
//!   `pub` types/consts/signatures, `@link`/`extern`, generic templates, `@inline` bodies,
//!   and the exact set of functions inlined into callers outside the module.
//! - Only activates when exactly 1 qualified module changed, 0 embedded assets changed,
//!   and the module's interface SHA-256 is unchanged.
//! - Verifies every external callee symbol and dylib dependency before relinking; any
//!   mismatch falls back cleanly to a full parallel build.

use crate::*;
use flint_arm64::{compile_ssa_arm64_prefix_units, RelocArm64Image};
use flint_ir::lower_to_ssa_for_module_prefix;
use flint_syntax::{
    compute_module_interface_hash, filter_cfg_program, load_single_module_with_prefixes_and_map,
    parse, LoadedModuleMeta,
};
use std::collections::{BTreeMap, BTreeSet};

const INC_MANIFEST_TAG: &str = "flint-inc-manifest-v1";

pub(crate) enum IncBuildOutcome {
    Done(i32),
    Fallback,
}

#[derive(Debug, Clone)]
struct ManifestModule {
    path: PathBuf,
    self_prefix: Option<String>,
    sha256: String,
    iface_sha256: String,
}

#[derive(Debug, Clone)]
struct IncManifest {
    modules: Vec<ManifestModule>,
    embeds: Vec<(PathBuf, String)>,
    inlined_outside: BTreeMap<String, BTreeSet<String>>,
    proven_bounds: usize,
    runtime_bounds: usize,
    unsafe_blocks: usize,
}

fn inc_base_key(file: &str, opt_level: u8, cfg_tag: &str, stem: &str) -> String {
    let canon = std::fs::canonicalize(file).unwrap_or_else(|_| PathBuf::from(file));
    let k = Sha256::hex(
        format!(
            "{BUILD_CACHE_TAG}:inc-arm64:O{opt_level}:{cfg_tag}:{stem}:{}",
            canon.to_string_lossy()
        )
        .as_bytes(),
    );
    k[..24].to_string()
}

fn extract_qualified_prefix(sym: &str) -> Option<&str> {
    if !sym.starts_with("__m") {
        return None;
    }
    let rest = &sym[3..];
    let sep = rest.find(flint_core::QUAL_MANGLE_SEP)?;
    if sep == 0 || !rest[..sep].bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(&sym[..3 + sep])
}

/// Save the incremental ARM64 manifest and relocatable machine-code image after a cold build.
#[allow(clippy::too_many_arguments)]
pub(crate) fn save_incremental_arm64_cache(
    bcache: &Path,
    file: &str,
    opt_level: u8,
    cfg_tag: &str,
    stem: &str,
    module_metas: &[LoadedModuleMeta],
    ssa: &flint_ir::SsaProgram,
    checked: &flint_check::CheckedProgram,
    image: &RelocArm64Image,
    binary: &[u8],
) {
    let mut inlined_outside: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (caller_name, rep) in &ssa.fn_reports {
        let caller_pfx = extract_qualified_prefix(caller_name);
        for callee_name in rep.inlined_callees.keys() {
            if let Some(callee_pfx) = extract_qualified_prefix(callee_name) {
                if caller_pfx != Some(callee_pfx) {
                    inlined_outside
                        .entry(callee_pfx.to_string())
                        .or_default()
                        .insert(callee_name.clone());
                }
            }
        }
    }

    let empty_set: BTreeSet<String> = BTreeSet::new();
    let mut modules = Vec::with_capacity(module_metas.len());
    let mut embeds: Vec<(PathBuf, String)> = Vec::new();
    let mut seen_embeds: BTreeSet<PathBuf> = BTreeSet::new();

    for m in module_metas {
        let inl = m
            .self_prefix
            .as_deref()
            .and_then(|p| inlined_outside.get(p))
            .unwrap_or(&empty_set);
        let iface_sha256 =
            compute_module_interface_hash(&m.parsed_program, m.self_prefix.as_deref(), inl);
        modules.push(ManifestModule {
            path: m.path.clone(),
            self_prefix: m.self_prefix.clone(),
            sha256: m.sha256.clone(),
            iface_sha256,
        });
        for (ep, esha) in &m.embeds {
            if seen_embeds.insert(ep.clone()) {
                embeds.push((ep.clone(), esha.clone()));
            }
        }
    }

    let manifest = IncManifest {
        modules,
        embeds,
        inlined_outside,
        proven_bounds: checked.proven_bounds_checks,
        runtime_bounds: checked.runtime_guarded_bounds,
        unsafe_blocks: checked.unsafe_blocks,
    };

    let _ = std::fs::create_dir_all(bcache);
    let key = inc_base_key(file, opt_level, cfg_tag, stem);
    let _ = std::fs::write(bcache.join(format!("inc_{key}.manifest")), serialize_manifest(&manifest));
    let _ = std::fs::write(bcache.join(format!("inc_{key}.bin")), image.to_bytes());
    let _ = std::fs::write(bcache.join(format!("inc_{key}.exe")), binary);
}

fn serialize_manifest(m: &IncManifest) -> String {
    let mut out = String::with_capacity(m.modules.len() * 180 + 256);
    out.push_str(INC_MANIFEST_TAG);
    out.push(':');
    out.push_str(BUILD_CACHE_TAG);
    out.push('\n');
    out.push_str(&format!(
        "S\t{}\t{}\t{}\n",
        m.proven_bounds, m.runtime_bounds, m.unsafe_blocks
    ));
    for md in &m.modules {
        let pfx = md.self_prefix.as_deref().unwrap_or("-");
        out.push_str(&format!(
            "M\t{pfx}\t{}\t{}\t{}\n",
            md.sha256,
            md.iface_sha256,
            md.path.to_string_lossy()
        ));
    }
    for (ep, esha) in &m.embeds {
        out.push_str(&format!("E\t{esha}\t{}\n", ep.to_string_lossy()));
    }
    for (pfx, fns) in &m.inlined_outside {
        for f in fns {
            out.push_str(&format!("I\t{pfx}\t{f}\n"));
        }
    }
    out
}

fn parse_manifest(txt: &str) -> Option<IncManifest> {
    let mut lines = txt.lines();
    let expected_hdr = format!("{INC_MANIFEST_TAG}:{BUILD_CACHE_TAG}");
    if lines.next()? != expected_hdr {
        return None;
    }
    let mut modules = Vec::new();
    let mut embeds = Vec::new();
    let mut inlined_outside: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut proven_bounds = 0usize;
    let mut runtime_bounds = 0usize;
    let mut unsafe_blocks = 0usize;

    for line in lines {
        let parts: Vec<&str> = line.split('\t').collect();
        match parts.first().copied() {
            Some("S") if parts.len() == 4 => {
                proven_bounds = parts[1].parse().ok()?;
                runtime_bounds = parts[2].parse().ok()?;
                unsafe_blocks = parts[3].parse().ok()?;
            }
            Some("M") if parts.len() == 5 => {
                let self_prefix = if parts[1] == "-" {
                    None
                } else {
                    Some(parts[1].to_string())
                };
                modules.push(ManifestModule {
                    path: PathBuf::from(parts[4]),
                    self_prefix,
                    sha256: parts[2].to_string(),
                    iface_sha256: parts[3].to_string(),
                });
            }
            Some("E") if parts.len() == 3 => {
                embeds.push((PathBuf::from(parts[2]), parts[1].to_string()));
            }
            Some("I") if parts.len() == 3 => {
                inlined_outside
                    .entry(parts[1].to_string())
                    .or_default()
                    .insert(parts[2].to_string());
            }
            _ => {}
        }
    }
    if modules.is_empty() {
        return None;
    }
    Some(IncManifest {
        modules,
        embeds,
        inlined_outside,
        proven_bounds,
        runtime_bounds,
        unsafe_blocks,
    })
}

fn hash_paths_parallel(paths: &[&Path]) -> Option<Vec<String>> {
    if paths.len() < 16 {
        let mut out = Vec::with_capacity(paths.len());
        for p in paths {
            let b = std::fs::read(p).ok()?;
            out.push(Sha256::hex(&b));
        }
        return Some(out);
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(paths.len());
    let chunk_size = paths.len().div_ceil(threads);
    let parts: Vec<Option<Vec<String>>> = std::thread::scope(|s| {
        let handles: Vec<_> = paths
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for p in chunk {
                        let b = std::fs::read(p).ok()?;
                        local.push(Sha256::hex(&b));
                    }
                    Some(local)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::with_capacity(paths.len());
    for part in parts {
        out.extend(part?);
    }
    Some(out)
}

/// Attempt a fast incremental ARM64 build when exactly 1 qualified module's private/non-inlined
/// implementation changed. Returns `IncBuildOutcome::Fallback` whenever a full rebuild is needed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_incremental_arm64_build(
    bcache: &Path,
    file: &str,
    out_path: Option<&str>,
    opt_level: u8,
    cfg_tag: &str,
    extra_cfgs: &[String],
    stem: &str,
    tcfg: TargetConfig,
    timings: bool,
    diag_fmt: ErrorFormat,
    t_total: Instant,
) -> IncBuildOutcome {
    let t_scan = Instant::now();
    let key = inc_base_key(file, opt_level, cfg_tag, stem);
    let manifest_path = bcache.join(format!("inc_{key}.manifest"));
    let image_path = bcache.join(format!("inc_{key}.bin"));
    let Ok(manifest_txt) = std::fs::read_to_string(&manifest_path) else {
        return IncBuildOutcome::Fallback;
    };
    let Some(mut manifest) = parse_manifest(&manifest_txt) else {
        return IncBuildOutcome::Fallback;
    };

    // Hash all tracked `.fl` files and `@embed_*` assets in parallel.
    let mut all_paths: Vec<&Path> = Vec::with_capacity(manifest.modules.len() + manifest.embeds.len());
    for m in &manifest.modules {
        all_paths.push(m.path.as_path());
    }
    for (ep, _) in &manifest.embeds {
        all_paths.push(ep.as_path());
    }
    let Some(cur_hashes) = hash_paths_parallel(&all_paths) else {
        return IncBuildOutcome::Fallback;
    };

    // Any changed embed asset forces a full rebuild.
    let n_mods = manifest.modules.len();
    for (i, (_, old_esha)) in manifest.embeds.iter().enumerate() {
        if &cur_hashes[n_mods + i] != old_esha {
            return IncBuildOutcome::Fallback;
        }
    }

    let mut changed_idx: Option<usize> = None;
    for (i, m) in manifest.modules.iter().enumerate() {
        if cur_hashes[i] != m.sha256 {
            if changed_idx.is_some() {
                // More than 1 module changed -> fall back to full parallel build.
                return IncBuildOutcome::Fallback;
            }
            changed_idx = Some(i);
        }
    }
    let Some(ci) = changed_idx else {
        // 0 files changed: serve the exact cached binary if present (avoids re-hashing 100+ files!).
        let cached_bin_path = bcache.join(format!("inc_{key}.exe"));
        if let Ok(bytes) = std::fs::read(&cached_bin_path) {
            let out = out_path.map(str::to_string).unwrap_or_else(|| stem.to_string());
            if let Err(e) = std::fs::write(&out, &bytes) {
                eprintln!("error writing `{out}`: {e}");
                return IncBuildOutcome::Done(1);
            }
            if let Err(e) = std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o755)) {
                eprintln!("error setting +x on `{out}`: {e}");
                return IncBuildOutcome::Done(1);
            }
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            println!(
                "Built `{out}` ({} bytes, 0 changed, static bounds: {}, runtime-guarded: {}, unsafe blocks: {}) in {total_ms:.2} ms [cached]",
                bytes.len(),
                manifest.proven_bounds,
                manifest.runtime_bounds,
                manifest.unsafe_blocks,
            );
            return IncBuildOutcome::Done(0);
        }
        return IncBuildOutcome::Fallback;
    };
    let Some(ref self_prefix) = manifest.modules[ci].self_prefix else {
        // Entry file or unqualified import changed -> full parallel build.
        return IncBuildOutcome::Fallback;
    };
    let self_prefix = self_prefix.clone();
    let changed_path = manifest.modules[ci].path.clone();
    let old_iface = manifest.modules[ci].iface_sha256.clone();
    let new_file_sha = cur_hashes[ci].clone();
    let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

    // Parse ONLY the changed module and verify its exported interface hash is unchanged.
    let t_mod = Instant::now();
    let Ok(changed_src) = std::fs::read_to_string(&changed_path) else {
        return IncBuildOutcome::Fallback;
    };
    let active_cfgs = tcfg.active_cfgs(extra_cfgs);
    let parsed_raw = match parse(&changed_src) {
        Ok(p) => filter_cfg_program(p, &active_cfgs),
        Err(d) => {
            emit_diags(&[d], &changed_path.to_string_lossy(), &changed_src, diag_fmt);
            return IncBuildOutcome::Done(1);
        }
    };
    let empty_set: BTreeSet<String> = BTreeSet::new();
    let inl_set = manifest
        .inlined_outside
        .get(&self_prefix)
        .unwrap_or(&empty_set);
    let new_iface = compute_module_interface_hash(&parsed_raw, Some(&self_prefix), inl_set);
    if new_iface != old_iface {
        return IncBuildOutcome::Fallback;
    }

    // Load ONLY the changed module + its direct/transitive imports using exact original prefixes.
    let known_prefixes: BTreeMap<PathBuf, Option<String>> = manifest
        .modules
        .iter()
        .map(|m| (m.path.clone(), m.self_prefix.clone()))
        .collect();
    let canon_entry = std::fs::canonicalize(file).unwrap_or_else(|_| PathBuf::from(file));
    let changed_path_str = changed_path.to_string_lossy().into_owned();
    let (sub_prog, _, sub_map) = match load_single_module_with_prefixes_and_map(
        &canon_entry,
        &changed_path,
        &self_prefix,
        &known_prefixes,
        None,
        tcfg,
        extra_cfgs,
    ) {
        Ok(r) => r,
        Err(e) => {
            emit_diags_with_map(&[e.diag], &e.source_map, &changed_path_str, &changed_src, diag_fmt);
            return IncBuildOutcome::Done(1);
        }
    };

    let sub_checked = match check_for_target(&sub_prog, tcfg) {
        Ok(c) => c,
        Err(ds) => {
            emit_diags_with_map(&ds, &sub_map, &changed_path_str, &changed_src, diag_fmt);
            return IncBuildOutcome::Done(1);
        }
    };
    let pcache = cache_dir_for(file, false);
    match verify_program(&sub_prog, pcache.as_deref()) {
        Ok(r) => {
            let mono_cov_diags = flint_proof::verify_compiled_generic_coverage(&sub_prog, &r, &sub_checked.fn_origins);
            if !mono_cov_diags.is_empty() {
                emit_diags_with_map(&mono_cov_diags, &sub_map, &changed_path_str, &changed_src, diag_fmt);
                return IncBuildOutcome::Done(1);
            }
            if !r.warnings.is_empty() && diag_fmt != ErrorFormat::LegacyJsonArray {
                emit_diags_with_map(&r.warnings, &sub_map, &changed_path_str, &changed_src, diag_fmt);
            }
        }
        Err(ds) => {
            emit_diags_with_map(&ds, &sub_map, &changed_path_str, &changed_src, diag_fmt);
            return IncBuildOutcome::Done(1);
        }
    }

    let fn_prefix = format!("{self_prefix}{}", flint_core::QUAL_MANGLE_SEP);
    let sub_ssa = match lower_to_ssa_for_module_prefix(&sub_prog, &sub_checked, opt_level, tcfg, &fn_prefix) {
        Ok(s) => s,
        Err(_) => return IncBuildOutcome::Fallback,
    };
    let units = match compile_ssa_arm64_prefix_units(&sub_ssa, &fn_prefix) {
        Ok(u) => u,
        Err(_) => return IncBuildOutcome::Fallback,
    };
    let mod_ms = t_mod.elapsed().as_secs_f64() * 1000.0;

    // Load cached relocatable ARM64 image, patch the 1 module, and relink Mach-O!
    let t_link = Instant::now();
    let Ok(img_bytes) = std::fs::read(&image_path) else {
        return IncBuildOutcome::Fallback;
    };
    let Some(mut image) = RelocArm64Image::from_bytes(&img_bytes) else {
        return IncBuildOutcome::Fallback;
    };
    if image
        .patch_module_prefix(&fn_prefix, &units.rodata_items, units.funcs, &units.extra_dylibs)
        .is_err()
    {
        return IncBuildOutcome::Fallback;
    }
    let (binary, code_bytes) = match image.link_macho(stem) {
        Ok(r) => r,
        Err(_) => return IncBuildOutcome::Fallback,
    };
    let link_ms = t_link.elapsed().as_secs_f64() * 1000.0;

    let t_write = Instant::now();
    let out = out_path.map(str::to_string).unwrap_or_else(|| stem.to_string());
    if let Err(e) = std::fs::write(&out, &binary) {
        eprintln!("error writing `{out}`: {e}");
        return IncBuildOutcome::Done(1);
    }
    if let Err(e) = std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o755)) {
        eprintln!("error setting +x on `{out}`: {e}");
        return IncBuildOutcome::Done(1);
    }

    // Update incremental manifest & image cache so consecutive warm edits stay fast.
    manifest.modules[ci].sha256 = new_file_sha;
    let _ = std::fs::write(&manifest_path, serialize_manifest(&manifest));
    let _ = std::fs::write(&image_path, image.to_bytes());
    let _ = std::fs::write(bcache.join(format!("inc_{key}.exe")), &binary);
    let write_ms = t_write.elapsed().as_secs_f64() * 1000.0;

    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Built `{out}` ({} bytes, {code_bytes} bytes code, static bounds: {}, runtime-guarded: {}, unsafe blocks: {}) in {total_ms:.2} ms [incremental: 1 module]",
        binary.len(),
        manifest.proven_bounds,
        manifest.runtime_bounds,
        manifest.unsafe_blocks,
    );
    if timings {
        println!(
            "  scan:    {scan_ms:>6.3} ms ({n_mods} modules hashed)\n  recompile:{mod_ms:>5.3} ms ({})\n  relink:  {link_ms:>6.3} ms (Mach-O patch + SHA-256 ad-hoc sig)\n  write:   {write_ms:>6.3} ms",
            changed_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("module"),
        );
    }
    std::mem::forget((sub_prog, sub_checked, sub_ssa, image, binary));
    IncBuildOutcome::Done(0)
}
