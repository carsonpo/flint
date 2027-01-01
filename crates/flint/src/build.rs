//! CLI commands: `flint check`, `flint test`, and `flint build`.

use crate::*;

fn print_check_usage() {
    eprintln!(
        "usage: flint check <file> [--cfg <name>]... [--strict-termination] [--error-format=human|json] [--json] [--no-cache]\n\
         \n\
         Type-check, borrow/effect-check, Tier-1 bounds-prove, and Tier-2 verify a Flint program.\n\
         \n\
         Options:\n\
         \t--cfg <name>                Enable a conditional `@cfg(<name>)` flag (repeatable)\n\
         \t--strict-termination        Reject (F401) verified functions calling unproven functions\n\
         \t--error-format=human|json   Diagnostic output format (default: human)\n\
         \t--json                      Emit JSON summary (and legacy JSON array diagnostics)\n\
         \t--no-cache                  Bypass incremental check and proof caches\n\
         \t-h, --help                  Show this help message"
    );
}

fn print_build_usage() {
    eprintln!(
        "usage: flint build <file> [--target arm64|arm64-linux|x86_64-linux|x86_64-windows|wasm32] [--simd sse2|avx2|avx512|auto] [--cfg <name>]... [--strict-termination] [--emit exe|obj|staticlib|cdylib|py|header|js] [--no-glue] [--stack-size <bytes>] [--gui] [-o <out>] [--header <out.h>] [-O0|-O1|-Os|-Oz] [--timings] [--no-cache] [--error-format=human|json]\n\
         \n\
         Compile a verified Flint program directly to a native executable, library, or WebAssembly module.\n\
         \n\
         Options:\n\
         \t--target <arch>             Target: arm64 (macOS), arm64-linux, x86_64-linux, x86_64-windows, or wasm32 (default: this computer)\n\
         \t--simd <level>              x86-64 SIMD level: sse2 (default), avx2, avx512, or auto\n\
         \t--cfg <name>                Enable a conditional `@cfg(<name>)` flag (repeatable)\n\
         \t--strict-termination        Reject (F401) verified functions calling unproven functions\n\
         \t--emit <kind>               Output kind: exe (default), obj, staticlib, cdylib, py, header, js\n\
         \t--no-glue                   Omit JS/TS glue files when targeting wasm32\n\
         \t--gui                       Make a windowed program without a console (x86_64-windows)\n\
         \t--stack-size <bytes>        Stack size of a wasm32 module (default: 65536)\n\
         \t-o <out>                    Output file path\n\
         \t--header <out.h>            Write generated C header to <out.h>\n\
         \t-O0 | -O1 | -Os | -Oz       Optimization level (default: -O1)\n\
         \t--timings                   Print per-phase compilation timings\n\
         \t--no-cache                  Bypass incremental build and proof caches\n\
         \t--error-format=human|json   Diagnostic output format (default: human)\n\
         \t-h, --help                  Show this help message"
    );
}

pub(crate) fn cmd_check(args: &[String]) -> i32 {
    let mut file: Option<&str> = None;
    let mut json = false;
    let mut no_cache = false;
    let mut strict_termination = false;
    let mut extra_cfgs: Vec<String> = Vec::new();
    let mut err_fmt: Option<ErrorFormat> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" || a == "-h" {
            print_check_usage();
            return 0;
        } else if a == "--json" {
            json = true;
        } else if a == "--no-cache" {
            no_cache = true;
        } else if a == "--strict-termination" {
            strict_termination = true;
        } else if a == "--cfg" {
            i += 1;
            if let Some(c) = args.get(i) {
                extra_cfgs.push(c.clone());
            }
        } else if let Some(val) = a.strip_prefix("--error-format=") {
            match parse_error_format(val) {
                Ok(f) => err_fmt = Some(f),
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            }
        } else if a == "--error-format" {
            i += 1;
            let Some(val) = args.get(i) else {
                eprintln!("missing value for `--error-format` (expected `human` or `json`)");
                return 1;
            };
            match parse_error_format(val) {
                Ok(f) => err_fmt = Some(f),
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            }
        } else if !a.starts_with('-') && file.is_none() {
            file = Some(a);
        } else {
            eprintln!("unknown option `{a}`");
            return 1;
        }
        i += 1;
    }

    let Some(file) = file else {
        eprintln!("usage: flint check <file> [--cfg <name>]... [--strict-termination] [--error-format=human|json] [--json] [--no-cache]");
        return 1;
    };
    extra_cfgs.sort();
    let cfg_tag = extra_cfgs.join(",");
    let strict_tag = if strict_termination { ":strict-term" } else { "" };
    let diag_fmt = err_fmt.unwrap_or(if json {
        ErrorFormat::LegacyJsonArray
    } else {
        ErrorFormat::Human
    });

    let t0 = Instant::now();
    let bcache = build_cache_dir_for(file, no_cache);

    // Fast path: content-addressed incremental `flint check` cache hit (0 parsing, < 0.5 ms).
    if let Some(ref bc) = bcache {
        if let Some(fp) = try_fast_source_fp(bc, file) {
            let ck_key = Sha256::hex(format!("{BUILD_CACHE_TAG}:check:{cfg_tag}{strict_tag}:{fp}").as_bytes());
            let ck_path = bc.join(format!("chk_{}.txt", &ck_key[..24]));
            if let Ok(txt) = std::fs::read_to_string(&ck_path) {
                let parts: Vec<&str> = txt.trim().split('\t').collect();
                if parts.len() == 5 {
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let (sb, rb, ub, ds, vf) = (parts[0], parts[1], parts[2], parts[3], parts[4]);
                    if json {
                        println!(
                            "{{\"ok\":true,\"cached\":true,\"ms\":{ms:.3},\"static_bounds\":{sb},\"runtime_guarded_bounds\":{rb},\"unsafe_blocks\":{ub},\"proven_disjoint_spawns\":{ds},\"verified_fns\":{vf}}}"
                        );
                    } else {
                        println!(
                            "OK {file} in {ms:.2} ms [cached] (static bounds: {sb}, runtime-guarded: {rb}, unsafe blocks: {ub}, disjoint spawns: {ds}, Tier-2 verified fns: {vf})"
                        );
                    }
                    return 0;
                }
            }
        }
    }

    let src = match std::fs::read_to_string(file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error reading `{file}`: {e}");
            return 1;
        }
    };

    let loaded = match load_program_with_map(
        Path::new(file),
        None,
        TargetConfig::default_host(),
        &extra_cfgs,
        false,
    ) {
        Ok(p) => p,
        Err(e) => {
            emit_diags_with_map(&[e.diag], &e.source_map, file, &src, diag_fmt);
            return 1;
        }
    };
    let prog = loaded.program;
    let dep_paths = loaded.dep_paths;
    let src_fp = loaded.fingerprint;
    let source_map = loaded.source_map;

    let checked = match check(&prog) {
        Ok(c) => c,
        Err(ds) => {
            emit_diags_with_map(&ds, &source_map, file, &src, diag_fmt);
            return 1;
        }
    };
    let cache = cache_dir_for(file, no_cache);
    let verify_opts = flint_proof::VerifyOptions {
        strict_termination,
        ..Default::default()
    };
    let proof_report = match flint_proof::verify_program_with_options(&prog, cache.as_deref(), verify_opts) {
        Ok(r) => r,
        Err(ds) => {
            emit_diags_with_map(&ds, &source_map, file, &src, diag_fmt);
            return 1;
        }
    };
    let mono_cov_diags = flint_proof::verify_compiled_generic_coverage(&prog, &proof_report, &checked.fn_origins);
    if !mono_cov_diags.is_empty() {
        emit_diags_with_map(&mono_cov_diags, &source_map, file, &src, diag_fmt);
        return 1;
    }
    if !proof_report.warnings.is_empty() && diag_fmt != ErrorFormat::LegacyJsonArray {
        emit_diags_with_map(&proof_report.warnings, &source_map, file, &src, diag_fmt);
    }
    if let Some(ref bc) = bcache {
        save_depfile(bc, file, &dep_paths);
        let ck_key = Sha256::hex(format!("{BUILD_CACHE_TAG}:check:{cfg_tag}{strict_tag}:{src_fp}").as_bytes());
        let ck_path = bc.join(format!("chk_{}.txt", &ck_key[..24]));
        let summary = format!(
            "{}\t{}\t{}\t{}\t{}\n",
            checked.proven_bounds_checks,
            checked.runtime_guarded_bounds,
            checked.unsafe_blocks,
            checked.proven_disjoint_spawns,
            proof_report.records.len()
        );
        let _ = std::fs::write(&ck_path, summary);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    if json {
        println!(
            "{{\"ok\":true,\"ms\":{ms:.3},\"static_bounds\":{},\"runtime_guarded_bounds\":{},\"unsafe_blocks\":{},\"proven_disjoint_spawns\":{},\"verified_fns\":{}}}",
            checked.proven_bounds_checks,
            checked.runtime_guarded_bounds,
            checked.unsafe_blocks,
            checked.proven_disjoint_spawns,
            proof_report.records.len()
        );
    } else {
        println!(
            "OK {file} in {ms:.2} ms (static bounds: {}, runtime-guarded: {}, unsafe blocks: {}, disjoint spawns: {}, Tier-2 verified fns: {})",
            checked.proven_bounds_checks,
            checked.runtime_guarded_bounds,
            checked.unsafe_blocks,
            checked.proven_disjoint_spawns,
            proof_report.records.len()
        );
        for rec in &proof_report.records {
            let tag = if rec.cache_hit { "CACHED" } else { "PROVEN" };
            println!(
                "  [{tag}] {} ({} obligations, sha256={}..)",
                rec.fn_name,
                rec.obligations.len(),
                &rec.content_hash[..12]
            );
        }
    }
    0
}

pub(crate) fn resolve_target_config(target: &str, simd_opt: &str) -> Result<TargetConfig, String> {
    match target {
        "wasm32" => Ok(TargetConfig::wasm32()),
        "x86_64-linux" | "x86_64-windows" => {
            let simd = match simd_opt {
                "sse2" | "128" | "" => SimdWidth::W128,
                "avx2" | "256" => SimdWidth::W256,
                "avx512" | "512" => SimdWidth::W512,
                "auto" | "native" => TargetConfig::detect_host_x86_64_simd(),
                other => {
                    return Err(format!(
                        "unsupported --simd `{other}` (use `sse2`, `avx2`, `avx512`, or `auto`)"
                    ));
                }
            };
            if target == "x86_64-windows" {
                return Ok(TargetConfig::x86_64_windows(simd));
            }
            Ok(TargetConfig::x86_64(simd))
        }
        "arm64-linux" => Ok(TargetConfig::arm64_linux()),
        _ => Ok(TargetConfig::arm64()),
    }
}

pub(crate) fn cmd_test(args: &[String]) -> i32 {
    crate::test_runner::cmd_test(args)
}

pub(crate) fn cmd_build(args: &[String]) -> i32 {
    let mut file: Option<&str> = None;
    let mut out_path: Option<String> = None;
    let mut header_path: Option<String> = None;
    let mut target = HOST_TARGET;
    let mut target_explicit = false;
    let mut emit = "exe";
    let mut no_glue = false;
    let mut subsystem = Subsystem::Console;
    let mut stack_size: Option<u32> = None;
    let mut opt_level: u8 = 1;
    let mut timings = false;
    let mut no_cache = false;
    let mut strict_termination = false;
    let mut simd_opt = "sse2";
    let mut extra_cfgs: Vec<String> = Vec::new();
    let mut diag_fmt = ErrorFormat::Human;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some(val) = a.strip_prefix("--error-format=") {
            match parse_error_format(val) {
                Ok(f) => diag_fmt = f,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            }
            i += 1;
            continue;
        }
        match a {
            "--help" | "-h" => {
                print_build_usage();
                return 0;
            }
            "--error-format" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for `--error-format` (expected `human` or `json`)");
                    return 1;
                };
                match parse_error_format(val) {
                    Ok(f) => diag_fmt = f,
                    Err(e) => {
                        eprintln!("{e}");
                        return 1;
                    }
                }
            }
            "-o" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    out_path = Some(p.clone());
                }
            }
            "--header" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    header_path = Some(p.clone());
                }
            }
            "--emit" => {
                i += 1;
                if let Some(e) = args.get(i) {
                    emit = match e.as_str() {
                        "exe" | "bin" => "exe",
                        "obj" | "o" => "obj",
                        "staticlib" | "lib" | "a" => "staticlib",
                        "cdylib" | "dylib" | "so" => "cdylib",
                        "py" | "python" => "py",
                        "header" | "h" => "header",
                        "js" | "mjs" => "js",
                        other => {
                            eprintln!("unsupported --emit `{other}` (use `exe`, `obj`, `staticlib`, `cdylib`, `py`, `header`, or `js`)");
                            return 1;
                        }
                    };
                }
            }
            "--target" => {
                i += 1;
                if let Some(t) = args.get(i) {
                    target_explicit = true;
                    target = match t.as_str() {
                        "arm64" => "arm64",
                        "native" => HOST_TARGET,
                        "x86_64" | "x86_64-linux" | "linux" => "x86_64-linux",
                        "arm64-linux" | "aarch64-linux" => "arm64-linux",
                        "x86_64-windows" | "windows" => "x86_64-windows",
                        "wasm" | "wasm32" => "wasm32",
                        other => {
                            eprintln!("unsupported target `{other}` (use `arm64`, `arm64-linux`, `x86_64-linux`, `x86_64-windows`, or `wasm32`)");
                            return 1;
                        }
                    };
                }
            }
            "--no-glue" => no_glue = true,
            "--gui" => subsystem = Subsystem::Gui,
            "--stack-size" => {
                i += 1;
                let size = args.get(i).and_then(|v| v.parse().ok());
                if !size.is_some_and(|s| STACK_SIZES.contains(&s)) {
                    eprintln!(
                        "`--stack-size` needs a number of bytes from {} to {}",
                        STACK_SIZES.start(),
                        STACK_SIZES.end()
                    );
                    return 1;
                }
                stack_size = size;
            }
            "--simd" => {
                i += 1;
                if let Some(s) = args.get(i) {
                    simd_opt = s.as_str();
                }
            }
            "--cfg" => {
                i += 1;
                if let Some(c) = args.get(i) {
                    extra_cfgs.push(c.clone());
                }
            }
            "-O0" => opt_level = 0,
            "-O1" | "-O2" => opt_level = 1,
            "-Os" => opt_level = 2,
            "-Oz" => opt_level = 3,
            "--timings" => timings = true,
            "--no-cache" => no_cache = true,
            "--strict-termination" => strict_termination = true,
            s if !s.starts_with('-') && file.is_none() => file = Some(s),
            other => {
                eprintln!("unknown option `{other}`");
                return 1;
            }
        }
        i += 1;
    }

    if emit == "js" {
        if target_explicit && target != "wasm32" {
            eprintln!("--emit js targets `wasm32` (cannot combine with `--target {target}`)");
            return 1;
        }
        target = "wasm32";
    }
    if stack_size.is_some() && target != "wasm32" {
        eprintln!("`--stack-size` is only for `--target wasm32` and `--emit js`");
        return 1;
    }

    let Some(file) = file else {
        eprintln!("usage: flint build <file> [--target arm64|arm64-linux|x86_64-linux|x86_64-windows|wasm32] [--simd sse2|avx2|avx512|auto] [--cfg <name>]... [--strict-termination] [--emit exe|obj|staticlib|cdylib|py|header|js] [--no-glue] [--stack-size <bytes>] [--gui] [-o <out>] [--header <out.h>] [-O0|-O1|-Os|-Oz] [--timings] [--error-format=human|json]");
        return 1;
    };
    extra_cfgs.sort();
    let cfg_tag = extra_cfgs.join(",");
    let strict_tag = if strict_termination { ":strict-term" } else { "" };
    let tcfg = match resolve_target_config(target, simd_opt) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };

    let src = match std::fs::read_to_string(file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error reading `{file}`: {e}");
            return 1;
        }
    };

    let t_total = Instant::now();
    let bcache = build_cache_dir_for(file, no_cache);
    let stem = Path::new(file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("a.out");

    // Fast path: check per-module incremental cache FIRST (single parallel hash pass over all files),
    // falling back to whole-program cache hit when no incremental manifest exists.
    if target == "arm64" && emit == "exe" {
        if let Some(ref bc) = bcache {
            if !strict_termination {
                if let inc_build::IncBuildOutcome::Done(rc) = inc_build::try_incremental_arm64_build(
                    bc,
                    file,
                    out_path.as_deref(),
                    opt_level,
                    &cfg_tag,
                    &extra_cfgs,
                    stem,
                    tcfg,
                    timings,
                    diag_fmt,
                    t_total,
                ) {
                    return rc;
                }
            }
            if let Some(fp) = try_fast_source_fp(bc, file) {
                let bin_key = Sha256::hex(
                    format!("{BUILD_CACHE_TAG}:arm64:O{opt_level}:{cfg_tag}{strict_tag}:{stem}:{fp}").as_bytes(),
                );
                let bin_cache_path = bc.join(format!("bin_{}.bin", &bin_key[..24]));
                let meta_cache_path = bc.join(format!("bin_{}.meta", &bin_key[..24]));
                if let (Ok(bytes), Ok(meta)) = (
                    std::fs::read(&bin_cache_path),
                    std::fs::read_to_string(&meta_cache_path),
                ) {
                    let parts: Vec<&str> = meta.trim().split('\t').collect();
                    if parts.len() == 4 {
                        let out = out_path.unwrap_or_else(|| stem.to_string());
                        if let Err(e) = write_program(&out, &bytes) {
                            eprintln!("error writing `{out}`: {e}");
                            return 1;
                        }
                        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                        println!(
                            "Built `{out}` ({} bytes, {} bytes code, static bounds: {}, runtime-guarded: {}, unsafe blocks: {}) in {total_ms:.2} ms [cached]",
                            bytes.len(),
                            parts[0],
                            parts[1],
                            parts[2],
                            parts[3],
                        );
                        return 0;
                    }
                }
            }
        }
    }

    let record_inc_meta = target == "arm64" && emit == "exe" && bcache.is_some() && !strict_termination;
    let t0 = Instant::now();
    let loaded = match load_program_with_map(
        Path::new(file),
        None,
        tcfg,
        &extra_cfgs,
        record_inc_meta,
    ) {
        Ok(p) => p,
        Err(e) => {
            emit_diags_with_map(&[e.diag], &e.source_map, file, &src, diag_fmt);
            return 1;
        }
    };
    let prog = loaded.program;
    let dep_paths = loaded.dep_paths;
    let src_fp = loaded.fingerprint;
    let module_metas = loaded.module_metas;
    let source_map = loaded.source_map;
    let t_parse = t0.elapsed();

    let t0 = Instant::now();
    let checked = match check_for_target(&prog, tcfg) {
        Ok(c) => c,
        Err(ds) => {
            emit_diags_with_map(&ds, &source_map, file, &src, diag_fmt);
            return 1;
        }
    };
    let t_check = t0.elapsed();

    let t0 = Instant::now();
    let cache = cache_dir_for(file, no_cache);
    let verify_opts = flint_proof::VerifyOptions {
        strict_termination,
        ..Default::default()
    };
    let proof_report = match flint_proof::verify_program_with_options(&prog, cache.as_deref(), verify_opts) {
        Ok(r) => r,
        Err(ds) => {
            emit_diags_with_map(&ds, &source_map, file, &src, diag_fmt);
            return 1;
        }
    };
    let mono_cov_diags = flint_proof::verify_compiled_generic_coverage(&prog, &proof_report, &checked.fn_origins);
    if !mono_cov_diags.is_empty() {
        emit_diags_with_map(&mono_cov_diags, &source_map, file, &src, diag_fmt);
        return 1;
    }
    if !proof_report.warnings.is_empty() && diag_fmt != ErrorFormat::LegacyJsonArray {
        emit_diags_with_map(&proof_report.warnings, &source_map, file, &src, diag_fmt);
    }
    let t_proof = t0.elapsed();

    if emit == "header" {
        let hdr = c_header::generate_c_header(&prog, &checked, stem);
        let out = out_path.unwrap_or_else(|| format!("{stem}.h"));
        if let Err(e) = std::fs::write(&out, &hdr) {
            eprintln!("error writing `{out}`: {e}");
            return 1;
        }
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        println!("Generated C header `{out}` ({} bytes) in {total_ms:.2} ms", hdr.len());
        return 0;
    }

    if (target == "arm64-linux" || target == "x86_64-windows") && emit != "exe" && emit != "header" {
        eprintln!("--emit {emit} is supported for `arm64` and `x86_64-linux` (`{target}` makes executables)");
        return 1;
    }
    if subsystem == Subsystem::Gui && target != "x86_64-windows" {
        eprintln!("--gui is an option for `--target x86_64-windows`");
        return 1;
    }

    if emit == "obj" || emit == "staticlib" {
        if target == "wasm32" {
            eprintln!("--emit {emit} is supported for `arm64` and `x86_64-linux` (use default --emit exe for `wasm32`)");
            return 1;
        }
        let t0 = Instant::now();
        let ssa = match lower_to_ssa_for_target(&prog, &checked, opt_level, tcfg) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SSA lowering error: {e}");
                return 1;
            }
        };
        let t_ir = t0.elapsed();

        let t0 = Instant::now();
        let (obj_bytes, code_bytes, exported_syms) = if target == "x86_64-linux" {
            match compile_ssa_x86_64_object(&ssa) {
                Ok(art) => (art.object, art.code_bytes, art.exported_syms),
                Err(e) => {
                    eprintln!("x86_64-linux object codegen error: {e}");
                    return 1;
                }
            }
        } else {
            match compile_ssa_arm64_object(&ssa) {
                Ok(art) => (art.object, art.code_bytes, art.exported_macho_syms),
                Err(e) => {
                    eprintln!("arm64 object codegen error: {e}");
                    return 1;
                }
            }
        };
        let t_codegen = t0.elapsed();

        let t0 = Instant::now();
        let (out, final_bytes, kind_desc) = if emit == "obj" {
            let out = out_path.unwrap_or_else(|| format!("{stem}.o"));
            (out, obj_bytes, "relocatable object")
        } else {
            let out = out_path.unwrap_or_else(|| format!("lib{stem}.a"));
            let obj_member_name = format!("{stem}.o");
            let archive = if target == "x86_64-linux" {
                build_sysv_archive(&obj_member_name, &obj_bytes, &exported_syms)
            } else {
                build_bsd_archive(&obj_member_name, &obj_bytes, &exported_syms)
            };
            let hdr_out = header_path.unwrap_or_else(|| {
                let p = Path::new(&out);
                p.with_extension("h").to_string_lossy().into_owned()
            });
            let hdr = c_header::generate_c_header(&prog, &checked, stem);
            if let Err(e) = std::fs::write(&hdr_out, &hdr) {
                eprintln!("error writing header `{hdr_out}`: {e}");
                return 1;
            }
            (out, archive, "static library")
        };

        if let Err(e) = std::fs::write(&out, &final_bytes) {
            eprintln!("error writing `{out}`: {e}");
            return 1;
        }
        let t_write = t0.elapsed();
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        println!(
            "Built {target} {kind_desc} `{out}` ({} bytes, {code_bytes} bytes code, {} export(s)) in {total_ms:.2} ms",
            final_bytes.len(),
            exported_syms.len()
        );
        if timings {
            println!(
                "  parse:   {:>6.3} ms\n  check:   {:>6.3} ms (Tier-1 bounds proven: {})\n  proof:   {:>6.3} ms\n  ssa+opt: {:>6.3} ms\n  codegen: {:>6.3} ms\n  write:   {:>6.3} ms",
                t_parse.as_secs_f64() * 1000.0,
                t_check.as_secs_f64() * 1000.0,
                checked.proven_bounds_checks,
                t_proof.as_secs_f64() * 1000.0,
                t_ir.as_secs_f64() * 1000.0,
                t_codegen.as_secs_f64() * 1000.0,
                t_write.as_secs_f64() * 1000.0,
            );
        }
        return 0;
    }

    if emit == "cdylib" || emit == "py" {
        if target == "wasm32" {
            eprintln!("--emit {emit} is supported for `arm64` and `x86_64-linux` (use default --emit exe for `wasm32`)");
            return 1;
        }
        let t0 = Instant::now();
        let ssa = match lower_to_ssa_for_target(&prog, &checked, opt_level, tcfg) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SSA lowering error: {e}");
                return 1;
            }
        };
        let t_ir = t0.elapsed();

        let lib_ext = if target == "x86_64-linux" { "so" } else { "dylib" };
        let (py_out_opt, lib_out, py_stem, lib_filename) = if emit == "py" {
            let py_out = out_path.unwrap_or_else(|| format!("{stem}.py"));
            let py_p = Path::new(&py_out);
            let py_stem = py_p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(stem)
                .to_string();
            let lib_filename = format!("_{py_stem}.{lib_ext}");
            let lib_p = match py_p.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => parent.join(&lib_filename),
                _ => PathBuf::from(&lib_filename),
            };
            (Some(py_out), lib_p.to_string_lossy().into_owned(), py_stem, lib_filename)
        } else {
            let lib_out = out_path.unwrap_or_else(|| format!("lib{stem}.{lib_ext}"));
            let lib_filename = Path::new(&lib_out)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("libflint")
                .to_string();
            (None, lib_out, stem.to_string(), lib_filename)
        };

        let t0 = Instant::now();
        let (lib_bytes, code_bytes, exported_syms) = if target == "x86_64-linux" {
            match compile_ssa_x86_64_so(&ssa, &lib_filename) {
                Ok(art) => (art.so, art.code_bytes, art.exported_syms),
                Err(e) => {
                    eprintln!("x86_64-linux shared library codegen error: {e}");
                    return 1;
                }
            }
        } else {
            let install_name = format!("@rpath/{lib_filename}");
            match compile_ssa_arm64_dylib(&ssa, &install_name) {
                Ok(art) => (art.dylib, art.code_bytes, art.exported_syms),
                Err(e) => {
                    eprintln!("arm64 dylib codegen error: {e}");
                    return 1;
                }
            }
        };
        let t_codegen = t0.elapsed();

        let t0 = Instant::now();
        if let Err(e) = write_program(&lib_out, &lib_bytes) {
            eprintln!("error writing `{lib_out}`: {e}");
            return 1;
        }
        if let Some(ref hdr_out) = header_path {
            let hdr = c_header::generate_c_header(&prog, &checked, stem);
            if let Err(e) = std::fs::write(hdr_out, &hdr) {
                eprintln!("error writing header `{hdr_out}`: {e}");
                return 1;
            }
        }
        if let Some(ref py_out) = py_out_opt {
            let py_src = py_emit::generate_python_module(&prog, &checked, &py_stem, &lib_filename);
            if let Err(e) = std::fs::write(py_out, &py_src) {
                eprintln!("error writing `{py_out}`: {e}");
                return 1;
            }
        }
        let t_write = t0.elapsed();
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        if let Some(ref py_out) = py_out_opt {
            println!(
                "Built {target} Python module `{py_out}` + `{lib_out}` ({} bytes, {code_bytes} bytes code, {} export(s)) in {total_ms:.2} ms",
                lib_bytes.len(),
                exported_syms.len()
            );
        } else {
            println!(
                "Built {target} shared library `{lib_out}` ({} bytes, {code_bytes} bytes code, {} export(s)) in {total_ms:.2} ms",
                lib_bytes.len(),
                exported_syms.len()
            );
        }
        if timings {
            println!(
                "  parse:   {:>6.3} ms\n  check:   {:>6.3} ms (Tier-1 bounds proven: {})\n  proof:   {:>6.3} ms\n  ssa+opt: {:>6.3} ms\n  codegen: {:>6.3} ms\n  write:   {:>6.3} ms",
                t_parse.as_secs_f64() * 1000.0,
                t_check.as_secs_f64() * 1000.0,
                checked.proven_bounds_checks,
                t_proof.as_secs_f64() * 1000.0,
                t_ir.as_secs_f64() * 1000.0,
                t_codegen.as_secs_f64() * 1000.0,
                t_write.as_secs_f64() * 1000.0,
            );
        }
        return 0;
    }

    if target == "wasm32" {
        let t0 = Instant::now();
        let ssa = match lower_to_ssa_for_target(&prog, &checked, opt_level, tcfg) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SSA lowering error: {e}");
                return 1;
            }
        };
        let t_ir = t0.elapsed();

        let t0 = Instant::now();
        let export_abis = js_emit::build_wasm_export_abis(&prog, &checked, &ssa);
        let wasm_opts = WasmOptOptions {
            opt_size: opt_level >= 2,
            strip_unused_runtime: opt_level >= 2 && no_glue,
            stack_size,
        };
        let wasm_art = match compile_wasm_with_options(&ssa, &export_abis, wasm_opts) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("wasm32 codegen error: {e}");
                return 1;
            }
        };
        let t_codegen = t0.elapsed();

        let (wasm_path, mjs_path, dts_path) = if emit == "js" {
            let requested = out_path.unwrap_or_else(|| format!("{stem}.mjs"));
            let req_p = PathBuf::from(&requested);
            match req_p.extension().and_then(|s| s.to_str()) {
                Some("mjs") | Some("js") => (
                    req_p.with_extension("wasm"),
                    req_p.clone(),
                    req_p.with_extension("d.ts"),
                ),
                Some("wasm") => (
                    req_p.clone(),
                    req_p.with_extension("mjs"),
                    req_p.with_extension("d.ts"),
                ),
                _ => (
                    PathBuf::from(format!("{requested}.wasm")),
                    PathBuf::from(format!("{requested}.mjs")),
                    PathBuf::from(format!("{requested}.d.ts")),
                ),
            }
        } else {
            let wasm_p = PathBuf::from(out_path.unwrap_or_else(|| format!("{stem}.wasm")));
            let mjs_p = wasm_p.with_extension("mjs");
            let dts_p = wasm_p.with_extension("d.ts");
            (wasm_p, mjs_p, dts_p)
        };

        let wasm_file_name = wasm_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("module.wasm");

        let t0 = Instant::now();
        if let Some(parent) = wasm_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        if let Err(e) = std::fs::write(&wasm_path, &wasm_art.wasm) {
            eprintln!("error writing `{}`: {e}", wasm_path.display());
            return 1;
        }
        if !no_glue {
            let mjs = js_emit::generate_js_module(&prog, &checked, &ssa, wasm_file_name);
            let dts = js_emit::generate_ts_defs(&prog, &checked, &ssa);
            if let Err(e) = std::fs::write(&mjs_path, mjs) {
                eprintln!("error writing `{}`: {e}", mjs_path.display());
                return 1;
            }
            if let Err(e) = std::fs::write(&dts_path, dts) {
                eprintln!("error writing `{}`: {e}", dts_path.display());
                return 1;
            }
        }
        let t_write = t0.elapsed();
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        if no_glue {
            println!(
                "Built WASM `{}` ({} bytes, {} export(s), {} import(s)) in {total_ms:.2} ms",
                wasm_path.display(),
                wasm_art.wasm.len(),
                wasm_art.exports.len(),
                wasm_art.imports.len(),
            );
        } else {
            println!(
                "Built WASM `{}` ({} bytes, {} export(s), {} import(s)) + ESM `{}` + TS `{}` in {total_ms:.2} ms",
                wasm_path.display(),
                wasm_art.wasm.len(),
                wasm_art.exports.len(),
                wasm_art.imports.len(),
                mjs_path.display(),
                dts_path.display(),
            );
        }
        if timings {
            println!(
                "  parse:   {:>6.3} ms\n  check:   {:>6.3} ms (Tier-1 bounds proven: {})\n  proof:   {:>6.3} ms ({} verified fn(s))\n  ssa+opt: {:>6.3} ms\n  wasm32:  {:>6.3} ms (direct WASM 1.0 + SIMD128)\n  write:   {:>6.3} ms",
                t_parse.as_secs_f64() * 1000.0,
                t_check.as_secs_f64() * 1000.0,
                checked.proven_bounds_checks,
                t_proof.as_secs_f64() * 1000.0,
                proof_report.records.len(),
                t_ir.as_secs_f64() * 1000.0,
                t_codegen.as_secs_f64() * 1000.0,
                t_write.as_secs_f64() * 1000.0,
            );
            for p in &ssa.pass_log {
                println!("  pass:    {p}");
            }
        }
        // Short-lived CLI process exits immediately; skip ~70ms AST/IR drop churn.
        std::mem::forget((prog, checked, ssa, wasm_art));
        return 0;
    }

    if target == "x86_64-linux" {
        let t0 = Instant::now();
        let ssa = match lower_to_ssa_for_target(&prog, &checked, opt_level, tcfg) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SSA lowering error: {e}");
                return 1;
            }
        };
        let t_ir = t0.elapsed();

        let t0 = Instant::now();
        let x64_art = match compile_ssa_x86_64(&ssa) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("x86_64-linux codegen error: {e}");
                return 1;
            }
        };
        let t_codegen = t0.elapsed();

        let out = out_path.unwrap_or_else(|| format!("{stem}.elf"));
        let t0 = Instant::now();
        if let Err(e) = write_program(&out, &x64_art.binary) {
            eprintln!("error writing `{out}`: {e}");
            return 1;
        }
        let t_write = t0.elapsed();
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        println!(
            "Built Linux x86-64 ELF `{out}` ({} bytes, {} bytes code, {} dyn imports) in {total_ms:.2} ms",
            x64_art.binary.len(),
            x64_art.code_bytes,
            x64_art.imports.len()
        );
        if timings {
            println!(
                "  parse:   {:>6.3} ms\n  check:   {:>6.3} ms (Tier-1 bounds proven: {})\n  proof:   {:>6.3} ms\n  ssa+opt: {:>6.3} ms\n  x86-64:  {:>6.3} ms (direct ELF64 + DT_NEEDED libc/libdl)\n  write:   {:>6.3} ms",
                t_parse.as_secs_f64() * 1000.0,
                t_check.as_secs_f64() * 1000.0,
                checked.proven_bounds_checks,
                t_proof.as_secs_f64() * 1000.0,
                t_ir.as_secs_f64() * 1000.0,
                t_codegen.as_secs_f64() * 1000.0,
                t_write.as_secs_f64() * 1000.0,
            );
            println!("  imports: {}", x64_art.imports.join(", "));
            for p in &ssa.pass_log {
                println!("  pass:    {p}");
            }
        }
        // Short-lived CLI process exits immediately; skip ~70ms AST/IR drop churn.
        std::mem::forget((prog, checked, ssa, x64_art));
        return 0;
    }

    if target == "arm64-linux" {
        let t0 = Instant::now();
        let ssa = match lower_to_ssa_for_target(&prog, &checked, opt_level, tcfg) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SSA lowering error: {e}");
                return 1;
            }
        };
        let t_ir = t0.elapsed();
        let t0 = Instant::now();
        let art = match compile_ssa_arm64_linux(&ssa, false) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("arm64-linux codegen error: {e}");
                return 1;
            }
        };
        let t_codegen = t0.elapsed();
        let out = out_path.unwrap_or_else(|| format!("{stem}.elf"));
        if let Err(e) = write_program(&out, &art.binary) {
            eprintln!("error writing `{out}`: {e}");
            return 1;
        }
        if let Err(e) = std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o755)) {
            eprintln!("error setting +x on `{out}`: {e}");
            return 1;
        }
        println!(
            "Built Linux ARM64 ELF `{out}` ({} bytes, {} bytes code) in {:.2} ms",
            art.binary.len(),
            art.code_bytes,
            t_total.elapsed().as_secs_f64() * 1000.0
        );
        if timings {
            println!(
                "  parse:   {:>6.3} ms\n  check:   {:>6.3} ms (Tier-1 bounds proven: {})\n  proof:   {:>6.3} ms\n  ssa+opt: {:>6.3} ms\n  arm64:   {:>6.3} ms",
                t_parse.as_secs_f64() * 1000.0,
                t_check.as_secs_f64() * 1000.0,
                checked.proven_bounds_checks,
                t_proof.as_secs_f64() * 1000.0,
                t_ir.as_secs_f64() * 1000.0,
                t_codegen.as_secs_f64() * 1000.0,
            );
        }
        std::mem::forget((prog, checked, ssa, art));
        return 0;
    }

    if target == "x86_64-windows" {
        let t0 = Instant::now();
        let ssa = match lower_to_ssa_for_target(&prog, &checked, opt_level, tcfg) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SSA lowering error: {e}");
                return 1;
            }
        };
        let t_ir = t0.elapsed();
        let t0 = Instant::now();
        let art = match compile_ssa_x86_64_windows(&ssa, subsystem) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("x86_64-windows codegen error: {e}");
                return 1;
            }
        };
        let t_codegen = t0.elapsed();
        let out = out_path.unwrap_or_else(|| format!("{stem}.exe"));
        if let Err(e) = write_program(&out, &art.binary) {
            eprintln!("error writing `{out}`: {e}");
            return 1;
        }
        println!(
            "Built Windows x86-64 PE32+ `{out}` ({} bytes, {} bytes code) in {:.2} ms",
            art.binary.len(),
            art.code_bytes,
            t_total.elapsed().as_secs_f64() * 1000.0
        );
        if timings {
            println!(
                "  parse:   {:>6.3} ms\n  check:   {:>6.3} ms (Tier-1 bounds proven: {})\n  proof:   {:>6.3} ms\n  ssa+opt: {:>6.3} ms\n  x86_64:  {:>6.3} ms",
                t_parse.as_secs_f64() * 1000.0,
                t_check.as_secs_f64() * 1000.0,
                checked.proven_bounds_checks,
                t_proof.as_secs_f64() * 1000.0,
                t_ir.as_secs_f64() * 1000.0,
                t_codegen.as_secs_f64() * 1000.0,
            );
        }
        std::mem::forget((prog, checked, ssa, art));
        return 0;
    }

    let t0 = Instant::now();
    let ssa = match lower_to_ssa_for_target(&prog, &checked, opt_level, tcfg) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SSA lowering error: {e}");
            return 1;
        }
    };
    let t_ir = t0.elapsed();
    let t0 = Instant::now();
    let use_inc_reloc = !strict_termination
        && bcache.is_some()
        && ssa.http_server.is_none()
        && ssa.funcs.len() >= 64
        && module_metas.len() >= 4;
    let (artifact, reloc_image_opt) = if use_inc_reloc {
        match compile_ssa_arm64_with_reloc(&ssa, stem) {
            Ok((a, img)) => (a, Some(img)),
            Err(_) => match compile_ssa_arm64(&ssa, stem) {
                Ok(a) => (a, None),
                Err(e) => {
                    eprintln!("arm64 SSA codegen error: {e}");
                    return 1;
                }
            },
        }
    } else {
        match compile_ssa_arm64(&ssa, stem) {
            Ok(a) => (a, None),
            Err(e) => {
                eprintln!("arm64 SSA codegen error: {e}");
                return 1;
            }
        }
    };
    let t_codegen = t0.elapsed();

    if let Some(ref bc) = bcache {
        if let Some(ref img) = reloc_image_opt {
            inc_build::save_incremental_arm64_cache(
                bc,
                file,
                opt_level,
                &cfg_tag,
                stem,
                &module_metas,
                &ssa,
                &checked,
                img,
                &artifact.binary,
            );
        } else {
            save_depfile(bc, file, &dep_paths);
            let bin_key = Sha256::hex(
                format!("{BUILD_CACHE_TAG}:arm64:O{opt_level}:{cfg_tag}{strict_tag}:{stem}:{src_fp}").as_bytes(),
            );
            let _ = std::fs::write(bc.join(format!("bin_{}.bin", &bin_key[..24])), &artifact.binary);
            let _ = std::fs::write(
                bc.join(format!("bin_{}.meta", &bin_key[..24])),
                format!(
                    "{}\t{}\t{}\t{}\n",
                    artifact.code_bytes,
                    checked.proven_bounds_checks,
                    checked.runtime_guarded_bounds,
                    checked.unsafe_blocks
                ),
            );
        }
    }

    let out = out_path.unwrap_or_else(|| stem.to_string());
    let t0 = Instant::now();
    if let Err(e) = write_program(&out, &artifact.binary) {
        eprintln!("error writing `{out}`: {e}");
        return 1;
    }
    let t_write = t0.elapsed();
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Built `{out}` ({} bytes, {} bytes code, static bounds: {}, runtime-guarded: {}, unsafe blocks: {}) in {total_ms:.2} ms",
        artifact.binary.len(),
        artifact.code_bytes,
        checked.proven_bounds_checks,
        checked.runtime_guarded_bounds,
        checked.unsafe_blocks
    );
    if timings {
        println!(
            "  parse:   {:>6.3} ms\n  check:   {:>6.3} ms (Tier-1 bounds proven: {}, unsafe blocks: {}, disjoint spawns: {})\n  proof:   {:>6.3} ms ({} verified fn(s))\n  ssa+opt: {:>6.3} ms\n  arm64:   {:>6.3} ms (direct Mach-O + SHA-256 ad-hoc sig)\n  write:   {:>6.3} ms",
            t_parse.as_secs_f64() * 1000.0,
            t_check.as_secs_f64() * 1000.0,
            checked.proven_bounds_checks,
            checked.unsafe_blocks,
            checked.proven_disjoint_spawns,
            t_proof.as_secs_f64() * 1000.0,
            proof_report.records.len(),
            t_ir.as_secs_f64() * 1000.0,
            t_codegen.as_secs_f64() * 1000.0,
            t_write.as_secs_f64() * 1000.0,
        );
        for p in &ssa.pass_log {
            println!("  pass:    {p}");
        }
    }
    // Short-lived CLI process exits immediately; skip ~70ms AST/IR drop churn.
    std::mem::forget((prog, checked, ssa, artifact, module_metas, reloc_image_opt));
    0
}

