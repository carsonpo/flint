//! CLI command `flint explain` (--perf, --bounds, --assumptions, --asm, --proof, --api).

use crate::*;

pub(crate) fn count_unsafe_in_block(blk: &flint_syntax::Block) -> usize {
    let mut n = 0;
    for s in &blk.stmts {
        match s {
            flint_syntax::Stmt::Provide { effects, body, .. } => {
                if effects.iter().any(|e| e == "Unsafe") {
                    n += 1;
                }
                n += count_unsafe_in_block(body);
            }
            flint_syntax::Stmt::If { then_blk, else_blk, .. } => {
                n += count_unsafe_in_block(then_blk);
                if let Some(eb) = else_blk {
                    n += count_unsafe_in_block(eb);
                }
            }
            flint_syntax::Stmt::While { body, .. }
            | flint_syntax::Stmt::ForRange { body, .. }
            | flint_syntax::Stmt::Defer { body, .. }
            | flint_syntax::Stmt::Scope { body, .. }
            | flint_syntax::Stmt::Spawn { body, .. } => {
                n += count_unsafe_in_block(body);
            }
            _ => {}
        }
    }
    n
}

fn print_explain_usage() {
    eprintln!(
        "usage: flint explain <FNNN> | --perf [--target arm64|x86_64-linux] [--simd sse2|avx2|avx512|auto] [--fn <name>] <file> [fn] | --bounds <file> [fn] | --api [topic] | --assumptions <file> | --asm [--target arm64|x86_64-linux] [--fn <name>] <file> | --proof [--allow-sorry] [--strict-termination] [--emit-proof-trace <path>] <file>\n\
         \n\
         Inspect diagnostics, bounds proofs, performance/register usage, assembly, and formal proof certificates.\n\
         \n\
         Modes:\n\
         \t<FNNN>                                Explain a diagnostic code (e.g. F201, F210, F301)\n\
         \t--perf [opts] <file> [fn]             Frame, per-loop cost/pressure/hazards, spills, bounds\n\
         \t--bounds <file> [fn]                  List every runtime-guarded bounds check with line & source\n\
         \t--api [topic]                         Built-in ref: ops|buf|slice|simd|bounds|perf|all\n\
         \t--assumptions <file>                  3-way static/runtime/unsafe audit\n\
         \t--asm [opts] <file> [fn]              Emit disassembled ARM64 or x86-64 machine code\n\
         \t--proof [--allow-sorry] [--strict-termination] <file>  Emit Tier-1 + Tier-2 formal proof certificate\n\
         \t-h, --help                            Show this help message"
    );
}

const PROOF_USAGE: &str = "usage: flint explain --proof [--fn <name>]... [--no-cache] [--allow-sorry] [--strict-termination] [--emit-proof-trace <path>] <file>";

fn time_text(cache_hit: bool, t: std::time::Duration) -> String {
    if cache_hit {
        "cached".to_string()
    } else if t.as_millis() >= 1000 {
        format!("{:.2} s", t.as_secs_f64())
    } else {
        format!("{:.1} ms", t.as_secs_f64() * 1000.0)
    }
}

pub(crate) fn cmd_explain(args: &[String]) -> i32 {
    if args.is_empty() {
        print_explain_usage();
        return 1;
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_explain_usage();
        return 0;
    }
    if args[0] == "--api" {
        let topic = args.get(1).map(String::as_str).unwrap_or("all");
        print_api_reference(topic);
        return 0;
    }
    if args[0] == "--bounds" {
        let Some(file) = args.get(1) else {
            eprintln!("usage: flint explain --bounds <file> [fn_name]");
            return 1;
        };
        let filter = args.get(2).map(String::as_str);
        let src = std::fs::read_to_string(file).unwrap_or_default();
        let loaded = match load_program_with_map(
            Path::new(file),
            None,
            TargetConfig::default_host(),
            &[],
            false,
        ) {
            Ok(p) => p,
            Err(e) => {
                emit_diags_with_map(&[e.diag], &e.source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        let prog = loaded.program;
        let source_map = loaded.source_map;
        let checked = match check(&prog) {
            Ok(c) => c,
            Err(ds) => {
                emit_diags_with_map(&ds, &source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        println!(
            "Bounds audit for `{file}`: {} static, {} runtime-guarded, {} unsafe",
            checked.proven_bounds_checks, checked.runtime_guarded_bounds, checked.unsafe_blocks
        );
        let mut rt_shown = 0usize;
        for site in &checked.bounds_sites {
            if !site.is_runtime {
                continue;
            }
            if let Some(flt) = filter {
                if site.fn_name != flt {
                    continue;
                }
            }
            let (site_file, site_src, local_sp) = source_map.lookup_span_or_fallback(site.span);
            let (ln, col) = local_sp.line_col(site_src);
            let snippet = site_src
                .lines()
                .nth(ln.saturating_sub(1))
                .map(str::trim)
                .unwrap_or("");
            if site_file == file {
                println!(
                    "  [runtime] {:<22} L{:<4}:{:<3} {} (+{})  [{}]  | {}",
                    site.fn_name, ln, col, site.target, site.width, site.reason, snippet
                );
            } else {
                println!(
                    "  [runtime] {:<22} {}:L{:<4}:{:<3} {} (+{})  [{}]  | {}",
                    site.fn_name, site_file, ln, col, site.target, site.width, site.reason, snippet
                );
            }
            rt_shown += 1;
        }
        if rt_shown == 0 {
            println!("  (0 runtime-guarded bounds sites — all accesses statically eliminated!)");
        }
        println!("\nStatic-bounds proof shapes (0 runtime branch):");
        println!("  1. `for i in 0..b.len {{ b[i] }}` (or `let n = b.len; for i in 0..n`)");
        println!("  2. Power-of-2 mask: `if b.len == 0 {{ return }}; let mask = b.len - 1; b[idx & mask]`");
        println!("  3. Fixed stack array: `let mut a: [u64; 256] = [0; 256]; a[x & 255]`");
        println!("  4. Stride loop margin: `let mut i: usize = 0; while i + 16 <= s.len {{ ... i = i + 16 }}`");
        return 0;
    }
    if args[0] == "--assumptions" {
        let Some(file) = args.get(1) else {
            eprintln!("usage: flint explain --assumptions <file>");
            return 1;
        };
        let src = std::fs::read_to_string(file).unwrap_or_default();
        let loaded = match load_program_with_map(
            Path::new(file),
            None,
            TargetConfig::default_host(),
            &[],
            false,
        ) {
            Ok(p) => p,
            Err(e) => {
                emit_diags_with_map(&[e.diag], &e.source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        let prog = loaded.program;
        let source_map = loaded.source_map;
        let checked = match check(&prog) {
            Ok(c) => c,
            Err(ds) => {
                emit_diags_with_map(&ds, &source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        let mut trusted_fns: Vec<String> = Vec::new();
        let mut unsafe_sites: Vec<(String, usize)> = Vec::new();
        for item in &prog.items {
            if let flint_syntax::Item::Fn(f) = item {
                if f.attrs.iter().any(|a| a.name == "trusted") {
                    trusted_fns.push(f.name.clone());
                }
                let n_u = count_unsafe_in_block(&f.body);
                if n_u > 0 {
                    unsafe_sites.push((f.name.clone(), n_u));
                }
            }
        }
        println!("Assumptions audit for `{file}`:");
        println!(
            "  Statically eliminated bounds: {}\n  Runtime-guarded safe accesses: {}\n  `provide {{ Unsafe }}` blocks:   {}\n  `@trusted` functions:          {}\n  Disjoint parallel spawns:      {}",
            checked.proven_bounds_checks,
            checked.runtime_guarded_bounds,
            checked.unsafe_blocks,
            trusted_fns.len(),
            checked.proven_disjoint_spawns,
        );
        if !trusted_fns.is_empty() {
            println!("  @trusted fns: {}", trusted_fns.join(", "));
        }
        for (fname, cnt) in &unsafe_sites {
            println!("  [Unsafe x{cnt}] fn `{fname}`");
        }
        return 0;
    }
    if args[0] == "--perf" {
        let mut target = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            "x86_64-linux"
        } else {
            "arm64"
        };
        let mut simd_opt = "sse2";
        let mut fn_flag: Option<&str> = None;
        let mut pos: Vec<&str> = Vec::new();
        let mut idx = 1;
        while idx < args.len() {
            if args[idx] == "--target" {
                idx += 1;
                if let Some(t) = args.get(idx) {
                    target = match t.as_str() {
                        "arm64" => "arm64",
                        "native" => target,
                        "x86_64" | "x86_64-linux" | "linux" => "x86_64-linux",
                        other => {
                            eprintln!("unsupported --perf target `{other}`");
                            return 1;
                        }
                    };
                }
            } else if args[idx] == "--simd" {
                idx += 1;
                if let Some(s) = args.get(idx) {
                    simd_opt = s.as_str();
                }
            } else if args[idx] == "--fn" {
                idx += 1;
                if let Some(f) = args.get(idx) {
                    fn_flag = Some(f.as_str());
                }
            } else if let Some(rest) = args[idx].strip_prefix("--fn=") {
                fn_flag = Some(rest);
            } else {
                pos.push(args[idx].as_str());
            }
            idx += 1;
        }
        let Some(&file) = pos.first() else {
            eprintln!("usage: flint explain --perf [--target arm64|x86_64-linux] [--simd sse2|avx2|avx512|auto] [--fn <name>] <file> [fn_name]");
            return 1;
        };
        let tcfg = match resolve_target_config(target, simd_opt) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        };
        let filter = fn_flag.or_else(|| pos.get(1).copied());
        let src = std::fs::read_to_string(file).unwrap_or_default();
        let loaded = match load_program_with_map(Path::new(file), None, tcfg, &[], false) {
            Ok(p) => p,
            Err(e) => {
                emit_diags_with_map(&[e.diag], &e.source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        let prog = loaded.program;
        let source_map = loaded.source_map;
        let checked = match check_for_target(&prog, tcfg) {
            Ok(c) => c,
            Err(ds) => {
                emit_diags_with_map(&ds, &source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        let ssa = match lower_to_ssa_for_target(&prog, &checked, 1, tcfg) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SSA lowering error: {e}");
                return 1;
            }
        };
        let is_x64 = target == "x86_64-linux";
        let cg_map: std::collections::BTreeMap<String, flint_arm64::FnCodegenReport> = if is_x64 {
            match compile_ssa_x86_64(&ssa) {
                Ok(a) => a
                    .fn_codegen
                    .into_iter()
                    .map(|(k, v)| (k, x64_codegen_to_rep(v)))
                    .collect(),
                Err(e) => {
                    eprintln!("x86-64 codegen error: {e}");
                    return 1;
                }
            }
        } else {
            match compile_ssa_arm64(&ssa, "perf_explain") {
                Ok(a) => a.fn_codegen,
                Err(e) => {
                    eprintln!("arm64 codegen error: {e}");
                    return 1;
                }
            }
        };
        let mut names: Vec<&String> = cg_map.keys().collect();
        names.sort_by(|a, b| {
            cg_map[*b]
                .code_bytes
                .cmp(&cg_map[*a].code_bytes)
                .then_with(|| a.cmp(b))
        });
        let src = std::fs::read_to_string(file).unwrap_or_default();
        println!(
            "Compiler perf report for `{file}` [{target}] ({} live functions):",
            names.len()
        );
        for fname in names {
            if let Some(flt) = filter {
                if fname != flt {
                    continue;
                }
            }
            print_fn_perf_diag(
                fname,
                ssa.fn_reports.get(fname),
                cg_map.get(fname),
                &checked.bounds_sites,
                &src,
                None,
                None,
                is_x64,
            );
        }
        return 0;
    }
    if args[0] == "--asm" {
        let mut target = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            "x86_64-linux"
        } else {
            "arm64"
        };
        let mut simd_opt = "sse2";
        let mut fn_flag: Option<&str> = None;
        let mut pos: Vec<&str> = Vec::new();
        let mut idx = 1;
        while idx < args.len() {
            if args[idx] == "--target" {
                idx += 1;
                if let Some(t) = args.get(idx) {
                    target = match t.as_str() {
                        "arm64" => "arm64",
                        "native" => target,
                        "x86_64" | "x86_64-linux" | "linux" => "x86_64-linux",
                        other => {
                            eprintln!("unsupported --asm target `{other}`");
                            return 1;
                        }
                    };
                }
            } else if args[idx] == "--simd" {
                idx += 1;
                if let Some(s) = args.get(idx) {
                    simd_opt = s.as_str();
                }
            } else if args[idx] == "--fn" {
                idx += 1;
                if let Some(f) = args.get(idx) {
                    fn_flag = Some(f.as_str());
                }
            } else if let Some(rest) = args[idx].strip_prefix("--fn=") {
                fn_flag = Some(rest);
            } else {
                pos.push(args[idx].as_str());
            }
            idx += 1;
        }
        let Some(&file) = pos.first() else {
            eprintln!("usage: flint explain --asm [--target arm64|x86_64-linux] [--simd sse2|avx2|avx512|auto] [--fn <name>] <file> [fn_name]");
            return 1;
        };
        let fn_filter = fn_flag.or_else(|| pos.get(1).copied());
        let tcfg = match resolve_target_config(target, simd_opt) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        };
        let src = std::fs::read_to_string(file).unwrap_or_default();
        let loaded = match load_program_with_map(Path::new(file), None, tcfg, &[], false) {
            Ok(p) => p,
            Err(e) => {
                emit_diags_with_map(&[e.diag], &e.source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        let prog = loaded.program;
        let source_map = loaded.source_map;
        let checked = match check_for_target(&prog, tcfg) {
            Ok(c) => c,
            Err(ds) => {
                emit_diags_with_map(&ds, &source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        let ssa = match lower_to_ssa_for_target(&prog, &checked, 1, tcfg) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SSA lowering error: {e}");
                return 1;
            }
        };
        if target == "x86_64-linux" {
            let artifact = match compile_ssa_x86_64(&ssa) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("x86-64 codegen error: {e}");
                    return 1;
                }
            };
            match disassemble_x86_64_elf(&artifact.binary, fn_filter) {
                Ok(txt) => {
                    println!("{txt}");
                    return 0;
                }
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            }
        } else {
            let artifact = match compile_ssa_arm64_with_asm(&ssa, "explain") {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("arm64 codegen error: {e}");
                    return 1;
                }
            };
            if let Some(fname) = fn_filter {
                match filter_arm64_asm(&artifact.asm_listing, fname) {
                    Ok(section) => {
                        println!("{section}");
                        return 0;
                    }
                    Err(avail) => {
                        eprintln!(
                            "function `{fname}` not found in ARM64 assembly (available: {})",
                            avail.join(", ")
                        );
                        return 1;
                    }
                }
            } else {
                println!("{}", artifact.asm_listing);
                return 0;
            }
        }
    }
    if args[0] == "--proof" {
        let mut allow_sorry = false;
        let mut strict_termination = false;
        let mut trace_path: Option<String> = None;
        let mut file_arg: Option<&str> = None;
        let mut no_cache = false;
        let mut only: Vec<String> = Vec::new();
        let mut ai = 1;
        while ai < args.len() {
            let a = &args[ai];
            if a == "--allow-sorry" {
                allow_sorry = true;
            } else if a == "--strict-termination" {
                strict_termination = true;
            } else if a == "--no-cache" {
                no_cache = true;
            } else if a == "--fn" {
                ai += 1;
                let Some(name) = args.get(ai) else {
                    eprintln!("{PROOF_USAGE}");
                    return 1;
                };
                only.push(name.clone());
            } else if a == "--emit-proof-trace" {
                ai += 1;
                if ai >= args.len() {
                    eprintln!("{PROOF_USAGE}");
                    return 1;
                }
                trace_path = Some(args[ai].clone());
            } else if let Some(p) = a.strip_prefix("--emit-proof-trace=") {
                trace_path = Some(p.to_string());
            } else if file_arg.is_none() {
                file_arg = Some(a.as_str());
            }
            ai += 1;
        }
        let Some(file) = file_arg else {
            eprintln!("{PROOF_USAGE}");
            return 1;
        };
        if !only.is_empty() && trace_path.is_some() {
            eprintln!("`--emit-proof-trace` needs the proofs of the full file: do not use it with `--fn`");
            return 1;
        }
        let src = std::fs::read_to_string(file).unwrap_or_default();
        let loaded = match load_program_with_map(
            Path::new(file),
            None,
            TargetConfig::default_host(),
            &[],
            false,
        ) {
            Ok(p) => p,
            Err(e) => {
                emit_diags_with_map(&[e.diag], &e.source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        let prog = loaded.program;
        let source_map = loaded.source_map;
        let checked = match check(&prog) {
            Ok(c) => c,
            Err(ds) => {
                emit_diags_with_map(&ds, &source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        let opts = flint_proof::VerifyOptions {
            allow_sorry,
            emit_trace: trace_path.is_some(),
            strict_termination,
            max_workers: None,
        };
        let t0 = std::time::Instant::now();
        let cache = crate::cache_dir_for(file, no_cache);
        let result = if only.is_empty() {
            flint_proof::verify_program_with_options(&prog, cache.as_deref(), opts)
        } else {
            flint_proof::verify_only(&prog, cache.as_deref(), opts, &only)
        };
        let proof_time = t0.elapsed();
        let report = match result {
            Ok(r) => r,
            Err(ds) => {
                emit_diags_with_map(&ds, &source_map, file, &src, ErrorFormat::Human);
                return 1;
            }
        };
        let mono_cov_diags = if only.is_empty() {
            flint_proof::verify_compiled_generic_coverage(&prog, &report, &checked.fn_origins)
        } else {
            Vec::new()
        };
        if !mono_cov_diags.is_empty() {
            emit_diags_with_map(&mono_cov_diags, &source_map, file, &src, ErrorFormat::Human);
            return 1;
        }
        if !report.warnings.is_empty() {
            emit_diags_with_map(&report.warnings, &source_map, file, &src, ErrorFormat::Human);
        }

        let mut trusted_count = 0usize;
        for item in &prog.items {
            if let flint_syntax::Item::Fn(f) = item {
                if f.attrs.iter().any(|a| a.name == "trusted") {
                    trusted_count += 1;
                }
            }
        }

        let n_thms = report
            .records
            .iter()
            .filter(|r| matches!(r.kind, flint_proof::ProofItemKind::Theorem | flint_proof::ProofItemKind::Lemma))
            .count();
        let n_fns = report
            .records
            .iter()
            .filter(|r| r.kind == flint_proof::ProofItemKind::Function)
            .count();

        if only.is_empty() {
            println!("=== Flint Formal Proof Certificate: {file} ===");
        } else {
            println!("=== Flint proof of {} only: {file} ===", only.join(", "));
        }
        println!(
            "Tier-1 statically proven bounds checks: {} (runtime-guarded: {}, disjoint spawns: {})",
            checked.proven_bounds_checks,
            checked.runtime_guarded_bounds,
            checked.proven_disjoint_spawns
        );
        println!(
            "Tier-2 proof kernel: {} ({} theorem(s)/lemma(s), {} verified fn(s))",
            report.kernel_version, n_thms, n_fns
        );

        for rec in &report.records {
            let tag = match rec.kind {
                flint_proof::ProofItemKind::Theorem => "theorem",
                flint_proof::ProofItemKind::Lemma => "lemma",
                flint_proof::ProofItemKind::Function => "fn",
            };
            println!(
                "\n[{tag}] {}  (sha256: {}, {})",
                rec.signature,
                &rec.content_hash[..rec.content_hash.len().min(16)],
                time_text(rec.cache_hit, rec.time)
            );
            for r in &rec.requires {
                println!("  requires:  {r}");
            }
            for e in &rec.ensures {
                println!("  ensures:   {e}");
            }
            for (li, lp) in rec.loops.iter().enumerate() {
                println!("  loop #{li}:");
                for inv in &lp.invariants {
                    println!("    invariant: {inv}");
                }
                println!("    decreases: {}", lp.decreases);
            }
            if !rec.lemmas_used.is_empty() {
                println!("  lemmas:    {}", rec.lemmas_used.join(", "));
            }
            if !rec.unproven_termination_deps.is_empty() {
                println!(
                    "  ends only if these unproven functions end: {}",
                    rec.unproven_termination_deps.join(", ")
                );
            }
            for ob in &rec.obligations {
                if ob.contains("SORRY") {
                    println!("  [WARN] {ob}");
                } else {
                    println!("  [QED]  {ob}");
                }
            }
        }

        let spec_time: std::time::Duration = report.spec_times.iter().map(|s| s.time).sum();
        let hits = report.records.iter().filter(|r| r.cache_hit).count()
            + report.spec_times.iter().filter(|s| s.cache_hit).count();
        println!(
            "\nTime: {:.2} s ({} proof(s) from the cache, {} proved now)",
            proof_time.as_secs_f64(),
            hits,
            report.records.len() + report.spec_times.len() - hits
        );
        let mut slow: Vec<(&str, std::time::Duration)> = report
            .records
            .iter()
            .filter(|r| !r.cache_hit)
            .map(|r| (r.fn_name.as_str(), r.time))
            .chain(report.spec_times.iter().filter(|s| !s.cache_hit).map(|s| (s.name.as_str(), s.time)))
            .filter(|(_, t)| t.as_millis() >= 100)
            .collect();
        slow.sort_by_key(|&(_, t)| std::cmp::Reverse(t));
        for (name, t) in slow.iter().take(10) {
            println!("  {:>8.2} s  {name}", t.as_secs_f64());
        }
        if spec_time.as_millis() >= 100 {
            println!("  {:>8.2} s  all spec functions together", spec_time.as_secs_f64());
        }
        if report.not_proved > 0 {
            println!(
                "NOT A PROOF OF THE FILE: {} other theorem(s) and function(s) were not proved. Their contracts were accepted.",
                report.not_proved
            );
        }

        let no_body: Vec<&str> = prog
            .items
            .iter()
            .filter_map(|item| match item {
                flint_syntax::Item::Fn(f) if f.spec_mode == flint_syntax::SpecMode::NoBody => Some(f.name.as_str()),
                _ => None,
            })
            .collect();
        let no_body = match no_body.len() {
            0 => String::new(),
            n => format!(", {n} spec fn(s) with no body: {}", no_body.join(", ")),
        };
        println!(
            "\nAxioms / Unchecked: {} sorry, {} Unsafe, {} @trusted{no_body}",
            report.sorry_count, checked.unsafe_blocks, trusted_count
        );
        let mut all_unproven_term: std::collections::BTreeSet<&str> =
            std::collections::BTreeSet::new();
        let mut fns_with_unproven_term = 0usize;
        for rec in &report.records {
            if !rec.unproven_termination_deps.is_empty() {
                fns_with_unproven_term += 1;
                for dep in &rec.unproven_termination_deps {
                    all_unproven_term.insert(dep.as_str());
                }
            }
        }
        if !all_unproven_term.is_empty() {
            let list: Vec<&str> = all_unproven_term.into_iter().collect();
            println!(
                "Termination dependencies: {} verified fn(s) end only if these unproven functions end: {} (pass --strict-termination to reject)",
                fns_with_unproven_term,
                list.join(", ")
            );
        }
        if let Some(out_path) = trace_path {
            let bundle = flint_proof::trace::TraceBundle {
                format_version: flint_proof::trace::TRACE_FORMAT_VERSION.to_string(),
                kernel_version: report.kernel_version.clone(),
                compiler_fingerprint: flint_core::COMPILER_FINGERPRINT.to_string(),
                source_file: file.to_string(),
                source_sha256: flint_core::sha256::Sha256::hex(src.as_bytes()),
                vcs: report.traces,
            };
            let json = bundle.to_json();
            if let Err(e) = std::fs::write(&out_path, json) {
                eprintln!("failed to write proof trace `{out_path}`: {e}");
                return 1;
            }
            println!(
                "Proof trace written: {} ({} VC(s))",
                out_path,
                bundle.vcs.len()
            );
        }
        return 0;
    }
    match explain_code(&args[0]) {
        Some(desc) => {
            println!("{desc}");
            0
        }
        None => {
            eprintln!("unknown diagnostic code `{}`", args[0]);
            1
        }
    }
}


pub(crate) fn format_callee_regs(regs: &[u32], is_x64: bool) -> String {
    if regs.is_empty() {
        return "none".to_string();
    }
    if is_x64 {
        regs.iter()
            .map(|&r| match r {
                3 => "rbx".to_string(),
                12 => "r12".to_string(),
                13 => "r13".to_string(),
                14 => "r14".to_string(),
                15 => "r15".to_string(),
                other => format!("r{other}"),
            })
            .collect::<Vec<_>>()
            .join(",")
    } else {
        regs.iter().map(|r| format!("x{r}")).collect::<Vec<_>>().join(",")
    }
}

pub(crate) fn filter_arm64_asm(listing: &str, fn_name: &str) -> Result<String, Vec<String>> {
    let target_hdr = format!("{fn_name}:");
    let mut avail: Vec<String> = Vec::new();
    let mut out: Vec<&str> = Vec::new();
    let mut active = false;
    for line in listing.lines() {
        let is_top_label = !line.is_empty()
            && !line.starts_with(' ')
            && !line.starts_with('\t')
            && !line.starts_with('.')
            && line.ends_with(':');
        if is_top_label {
            let sym = line.trim_end_matches(':');
            avail.push(sym.to_string());
            if line == target_hdr {
                active = true;
                out.push(line);
            } else if active {
                break;
            }
        } else if active {
            out.push(line);
        }
    }
    if out.is_empty() {
        Err(avail)
    } else {
        Ok(out.join("\n"))
    }
}

pub(crate) fn filter_objdump_asm(listing: &str, fn_name: &str) -> Result<String, Vec<String>> {
    let want_a = format!("<{fn_name}>:");
    let want_b = format!("<_{fn_name}>:");
    let mut avail: Vec<String> = Vec::new();
    let mut out: Vec<&str> = Vec::new();
    let mut active = false;
    for line in listing.lines() {
        let trimmed = line.trim();
        let is_sym_hdr = trimmed.ends_with(">:")
            && trimmed.contains('<')
            && trimmed
                .split_whitespace()
                .next()
                .is_some_and(|tok| !tok.is_empty() && tok.chars().all(|c| c.is_ascii_hexdigit()));
        if is_sym_hdr {
            if let Some(lt) = trimmed.find('<') {
                let sym = trimmed[lt + 1..].trim_end_matches(">:");
                avail.push(sym.to_string());
            }
            if trimmed.ends_with(&want_a) || trimmed.ends_with(&want_b) {
                active = true;
                out.push(line);
            } else if active {
                break;
            }
        } else if active {
            out.push(line);
        }
    }
    while out.last().is_some_and(|l| l.trim().is_empty()) {
        out.pop();
    }
    if out.is_empty() {
        Err(avail)
    } else {
        Ok(out.join("\n"))
    }
}

pub(crate) fn disassemble_x86_64_elf(
    binary: &[u8],
    fn_filter: Option<&str>,
) -> Result<String, String> {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = std::env::temp_dir().join(format!("flint_asm_{pid}_{nanos}.elf"));
    std::fs::write(&tmp_path, binary)
        .map_err(|e| format!("failed to write temp ELF for disassembly: {e}"))?;

    let output = Command::new("objdump")
        .arg("-d")
        .arg(&tmp_path)
        .output()
        .or_else(|_| Command::new("llvm-objdump").arg("-d").arg(&tmp_path).output());
    let _ = std::fs::remove_file(&tmp_path);

    let out = match output {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
        Ok(o) => {
            let stderr = String::from_utf8_lossy(&o.stderr);
            return Err(format!("objdump disassembly failed: {}", stderr.trim()));
        }
        Err(e) => {
            return Err(format!(
                "failed to invoke `objdump` / `llvm-objdump` for x86-64 disassembly: {e}"
            ));
        }
    };

    if let Some(fname) = fn_filter {
        match filter_objdump_asm(&out, fname) {
            Ok(section) => Ok(section),
            Err(avail) => Err(format!(
                "function `{fname}` not found in x86-64 assembly (available: {})",
                avail.join(", ")
            )),
        }
    } else {
        Ok(out.trim_end().to_string())
    }
}

pub(crate) fn x64_codegen_to_rep(r: flint_x86_64::X64FnCodegenReport) -> flint_arm64::FnCodegenReport {
    flint_arm64::FnCodegenReport {
        frame_bytes: r.frame_bytes,
        frameless: r.frameless,
        is_leaf: r.is_leaf,
        callee_saved_regs: r.callee_saved_regs.into_iter().map(u32::from).collect(),
        spilled_slots: r.spilled_slots,
        spilled_vals: r.spilled_vals,
        code_bytes: r.code_bytes,
        spilled_details: r.spilled_details,
        pc_span_map: r.pc_span_map,
        loops: r.loops,
    }
}

pub(crate) fn byte_off_to_line_col(src: &str, byte_off: usize) -> (usize, usize) {
    if byte_off == 0 || src.is_empty() {
        return (0, 0);
    }
    let clamped = byte_off.min(src.len());
    let mut line = 1usize;
    let mut last_nl = 0usize;
    for (idx, b) in src.as_bytes()[..clamped].iter().enumerate() {
        if *b == b'\n' {
            line += 1;
            last_nl = idx + 1;
        }
    }
    (line, clamped.saturating_sub(last_nl) + 1)
}

pub(crate) fn print_api_reference(topic: &str) {
    let show = |k: &str| topic == "all" || topic == k;
    println!("Flint Built-In API & Lowering Cheat Sheet (`flint explain --api [ops|buf|slice|simd|bounds|perf|all]`):\n");
    if show("ops") {
        println!("[ops] Scalars & Operators:");
        println!("  Types:   u8, u32, u64, usize, i64, bool, f32, f64, void");
        println!("  Ops:     + - * / %  & | ^ << >>  == != < <= > >=  && ||  ! (bool/bitwise)  unary - (i64/f32/f64)");
        println!("  Casts:   `x as u64`, `x as u32`, `x as u8`, `x as i64`, `x as f32`, `x as f64`");
        println!("  Branchless: `select(cond, if_true, if_false)` -> ARM64 `csel` / `fcsel` (evaluates both arms)");
        println!("  FP math: `sqrt(x)`, `abs(x)`, `fma(a, b, c)`, `min(a, b)`, `max(a, b)`");
        println!("           `f32_to_bits(x)->u32`, `f32_from_bits(u)->f32`, `f64_to_bits(x)->u64`, `f64_from_bits(u)->f64`\n");
    }
    if show("buf") || show("slice") {
        println!("[buf/slice] Safe Zero-Copy, Typed Struct/Enum Buf & Wide Memory Access (0 `Unsafe`):");
        println!("  Buf ctors (with Alloc): `Buf<T>::new()`, `::with_cap(n)`, `::zeros(n)` for u8/u32/u64/f32/f64 AND any copyable struct/enum!");
        println!("  View structs: non-owning `Slice<T>` fields allowed in non-linear view structs (MVS escape/invalidation checked: F222/F223).");
        println!("  Buf methods: `.len`, `.cap`, `.push(v)`, `.pop()`, `.clear()`, `.fill(v)`, `.resize(n, v)`, `.extend_slice(s)`, `.as_slice()`, `.slice(lo, hi)`, `.free()`");
        println!("  Safe unaligned wide loads  (Slice<u8>/Str/Buf<u8>, 1x ARM64 `ldr x`/`ldr w`):");
        println!("    `xs.load_u64_le(i) -> u64`   [requires Tier-1 proof `i + 8 <= xs.len`]");
        println!("    `xs.load_u32_le(i) -> u32`   [requires Tier-1 proof `i + 4 <= xs.len`]");
        println!("  Safe unaligned wide stores (mut Buf<u8>, 1x ARM64 `str x`/`str w`):");
        println!("    `buf.store_u64_le(i, val)`   [requires Tier-1 proof `i + 8 <= buf.len`]");
        println!("    `buf.store_u32_le(i, val)`   [requires Tier-1 proof `i + 4 <= buf.len`]\n");
    }
    if show("simd") {
        println!("[simd] Portable Native-Width SIMD (`--simd sse2|avx2|avx512|auto`) & Explicit Arch Dispatch:");
        println!("  Portable width-adaptive types (`u8xN`, `f32xN`, `f64xN`):");
        println!("    `u8xN::lanes()` -> 16 (NEON/WASM128/SSE2), 32 (AVX2), 64 (AVX-512) [Tier-1 bounds-proven!]");
        println!("    `f32xN::lanes()` -> 4 / 8 / 16;  `f64xN::lanes()` -> 2 / 4 / 8");
        println!("    `u8xN`: `splat`, `load`, `store`, `add`, `sub`, `avg` [(a+b)>>1], `or`, `and`, `xor`, `any_nonzero`, `count_eq`, `eq_mask`, `movemask`");
        println!("    `f32xN`/`f64xN`: `splat`, `load`, `store`, `add`, `sub`, `mul`, `div`, `min`, `max`, `fma`, `hsum`");
        println!("  Compile-time target & runtime CPUID dispatch:");
        println!("    `Target.is_x86_64()`, `Target.is_arm64()`, `Target.is_wasm32()`, `Target.simd_bits()` [dead branches pruned!]");
        println!("    `Cpu.has_avx2()`, `Cpu.has_avx512()` [live CPUID+XGETBV on x86-64; compile-time false on ARM64/WASM32]");
        println!("  Fixed widths: `u8x16/32/64`, `f32x4/8/16`, `f64x2/4/8`\n");
    }
    if show("bounds") {
        println!("[bounds] Tier-1 Static Bounds Proof Shapes (0 runtime branch; audit via `flint explain --bounds <file>`):");
        println!("  1. `for i in 0..xs.len {{ xs[i] }}` (or `let n = xs.len; for i in 0..n {{ xs[i] }}`)");
        println!("  2. Bitmask into non-empty power-of-2 Buf: `if b.len == 0 {{ return }}; let mask = b.len - 1; b[idx & mask]`");
        println!("  3. Fixed stack array `[T; N]`: `let mut a: [u64; 16] = [0; 16]; a[i & 15]`");
        println!("  4. Wrap-safe loop margin: `let mut i: usize = 0; while i + K <= xs.len {{ ... i = i + K }}`");
        println!("     (Note: `if i + K <= xs.len` for unconstrained `i` is rejected for wraparound; also guard `i <= xs.len` or start `i = 0`.)\n");
    }
    if show("perf") {
        println!("[perf] Predictable Compiler Floor & Profiling:");
        println!("  Inlining: tiny leaf fns (<=36 SSA insts, no loops/calls) inline automatically.");
        println!("            `@inline` always inlines (error if recursive). `@noinline` keeps cold paths out of hot frames.");
        println!("  Regalloc: 18 GPRs on ARM64 (x19..x28 callee-saved + caller-saved in leaves).");
        println!("            Run `flint profile <file> -- <args>` for line-level heat + spilled variable names + bounds sites!");
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn print_fn_perf_diag(
    fname: &str,
    opt_rep: Option<&flint_ir::FnOptReport>,
    cg_rep: Option<&flint_arm64::FnCodegenReport>,
    bounds_sites: &[flint_check::BoundsSite],
    src: &str,
    pct_hdr: Option<(f64, f64)>,
    hot_lines: Option<&[(usize, usize, f64)]>,
    is_x64: bool,
) {
    let hint_tag = match opt_rep.map(|r| r.inline_hint) {
        Some(flint_ir::InlineHint::Always) => " [@inline]",
        Some(flint_ir::InlineHint::Never) => " [@noinline]",
        _ => "",
    };
    if let Some((self_pct, incl_pct)) = pct_hdr {
        println!("  {fname}{hint_tag} ({self_pct:.1}% self, {incl_pct:.1}% incl):");
    } else {
        println!("  {fname}{hint_tag}:");
    }
    let src_lines: Vec<&str> = src.lines().collect();
    if let Some(cg) = cg_rep {
        let kind = if cg.frameless {
            "frameless leaf"
        } else if cg.is_leaf {
            "leaf"
        } else {
            "non-leaf"
        };
        let ssa_n = opt_rep.map(|r| r.ssa_insts).unwrap_or(0);
        println!(
            "    codegen: {} B frame ({kind}), callee-saved [{}] ({}), stack spills: {} slots + {} vals, {} B code, {} SSA insts",
            cg.frame_bytes,
            format_callee_regs(&cg.callee_saved_regs, is_x64),
            cg.callee_saved_regs.len(),
            cg.spilled_slots,
            cg.spilled_vals,
            cg.code_bytes,
            ssa_n,
        );
        if !cg.spilled_details.is_empty() {
            let top: Vec<String> = cg
                .spilled_details
                .iter()
                .take(8)
                .map(|(nm, off, uses)| {
                    let (ln, _) = byte_off_to_line_col(src, *off as usize);
                    if ln > 0 {
                        format!("{nm} (L{ln}, {uses} uses)")
                    } else {
                        format!("{nm} ({uses} uses)")
                    }
                })
                .collect();
            let more = if cg.spilled_details.len() > 8 {
                format!(", +{} more", cg.spilled_details.len() - 8)
            } else {
                String::new()
            };
            println!("    spilled: {}{more}", top.join(", "));
        }
    }
    if let Some(opt) = opt_rep {
        if opt.static_bounds > 0 || opt.runtime_bounds > 0 {
            println!(
                "    bounds:  {} static, {} runtime-guarded",
                opt.static_bounds, opt.runtime_bounds
            );
            let rt_sites: Vec<String> = bounds_sites
                .iter()
                .filter(|s| s.fn_name == fname && s.is_runtime)
                .take(8)
                .map(|s| {
                    let (ln, _) = byte_off_to_line_col(src, s.span.start);
                    format!("L{ln} ({} +{})", s.target, s.width)
                })
                .collect();
            if !rt_sites.is_empty() {
                let more = if opt.runtime_bounds > rt_sites.len() {
                    format!(", +{} more (use `flint explain --bounds`)", opt.runtime_bounds - rt_sites.len())
                } else {
                    String::new()
                };
                println!("    rt-sites: {}{more}", rt_sites.join(", "));
            }
        }
        if !opt.inlined_callees.is_empty() {
            let s: Vec<String> = opt
                .inlined_callees
                .iter()
                .map(|(k, v)| if *v > 1 { format!("{k} ({v}x)") } else { k.clone() })
                .collect();
            println!("    inlined: {}", s.join(", "));
        }
        if !opt.kept_calls.is_empty() {
            let s: Vec<String> = opt
                .kept_calls
                .iter()
                .map(|(k, (cnt, reason))| format!("{k} ({cnt}x: {reason})"))
                .collect();
            println!("    calls:   {}", s.join("; "));
        }
    }
    if let Some(hl) = hot_lines {
        if !hl.is_empty() {
            println!("    hot lines:");
            for &(ln, cnt, pct) in hl.iter().take(6) {
                let text = src_lines.get(ln.saturating_sub(1)).map(|s| s.trim()).unwrap_or("");
                println!("      {:>5.1}% ({:>4})  L{:<4} | {}", pct, cnt, ln, text);
            }
        }
    }
    if let Some(cg) = cg_rep {
        if !cg.loops.is_empty() {
            println!("    loops ({}):", cg.loops.len());
            for lp in &cg.loops {
                let (hdr_ln, _) = byte_off_to_line_col(src, lp.header_span as usize);
                let (min_ln, _) = byte_off_to_line_col(src, lp.min_span as usize);
                let (max_ln, _) = byte_off_to_line_col(src, lp.max_span as usize);
                let start_ln = if min_ln > 0 { min_ln } else { hdr_ln };
                let end_ln = max_ln.max(start_ln);
                let indent = "  ".repeat(lp.depth.saturating_sub(1) as usize);
                let loc = if start_ln > 0 && end_ln > start_ln {
                    if hdr_ln > 0 && hdr_ln != start_ln {
                        format!("L{start_ln}..L{end_ln} (hdr L{hdr_ln})")
                    } else {
                        format!("L{start_ln}..L{end_ln}")
                    }
                } else if start_ln > 0 {
                    format!("L{start_ln}")
                } else {
                    format!("bb{}", lp.header_block)
                };
                let depth_tag = if lp.depth > 1 {
                    format!(" [depth {}]", lp.depth)
                } else {
                    String::new()
                };
                println!(
                    "      {indent}loop {loc}{depth_tag}: {} insts ({} B, {} bb)",
                    lp.insts, lp.bytes, lp.block_count
                );

                // Peak GPR pressure + spilling + live-across-loop variable names
                let spill_clause = if lp.spilled_vars.is_empty() {
                    String::new()
                } else {
                    let shown: Vec<&str> = lp.spilled_vars.iter().take(6).map(String::as_str).collect();
                    let extra = if lp.spilled_vars.len() > 6 {
                        format!(", +{} more", lp.spilled_vars.len() - 6)
                    } else {
                        String::new()
                    };
                    format!(" (spilling: {}{extra})", shown.join(", "))
                };
                let live_clause = if lp.live_across.is_empty() {
                    "[]".to_string()
                } else {
                    let shown: Vec<&str> = lp.live_across.iter().take(16).map(String::as_str).collect();
                    let extra = if lp.live_across.len() > 16 {
                        format!(", +{} more", lp.live_across.len() - 16)
                    } else {
                        String::new()
                    };
                    format!("[{}{extra}]", shown.join(", "))
                };
                println!(
                    "        {indent}peak GPR pressure: {}/{}{spill_clause}; live across loop: {live_clause}",
                    lp.peak_gpr_pressure, lp.gpr_budget
                );

                // Runtime bounds guards falling inside this loop's source line span
                let mut rt_bounds_by_line: std::collections::BTreeMap<usize, usize> =
                    std::collections::BTreeMap::new();
                let mut rt_bounds_total = 0usize;
                if start_ln > 0 {
                    for site in bounds_sites {
                        if site.fn_name == fname && site.is_runtime {
                            let (sln, _) = byte_off_to_line_col(src, site.span.start);
                            if sln >= start_ln && sln <= end_ln {
                                *rt_bounds_by_line.entry(sln).or_insert(0) += 1;
                                rt_bounds_total += 1;
                            }
                        }
                    }
                }
                let total_bounds = rt_bounds_total + lp.check_guards;

                // Explicit loop-hazard flags: (a) 64-bit const remat, (b) bounds guards, (c) calls, (d) spills
                let mut hazards: Vec<String> = Vec::new();
                if lp.const_remat_count > 0 {
                    let vals: Vec<String> = lp
                        .const_remat_vals
                        .iter()
                        .take(4)
                        .map(|v| format!("0x{v:x}"))
                        .collect();
                    hazards.push(format!(
                        "64-bit const remat ({}x: {})",
                        lp.const_remat_count,
                        vals.join(", ")
                    ));
                }
                if total_bounds > 0 {
                    hazards.push(format!("bounds guard ({total_bounds}x)"));
                }
                if !lp.calls_in_loop.is_empty() {
                    let cs: Vec<String> = lp
                        .calls_in_loop
                        .iter()
                        .map(|(k, v)| format!("{k} ({v}x)"))
                        .collect();
                    hazards.push(format!("call [{}]", cs.join(", ")));
                }
                if lp.spills_in_loop > 0 {
                    hazards.push(format!("stack spill/reload ({}x)", lp.spills_in_loop));
                }
                if !hazards.is_empty() {
                    println!("        {indent}hazards: {}", hazards.join("; "));
                } else {
                    println!("        {indent}hazards: none");
                }

                // Aggregate per-span costs by source line number and print top heaviest lines
                #[derive(Default)]
                struct LineAgg {
                    insts: usize,
                    bytes: usize,
                    const_remat: bool,
                    spill: bool,
                    call: bool,
                    check: bool,
                    bounds_guard: bool,
                }
                let mut by_line: std::collections::BTreeMap<usize, LineAgg> =
                    std::collections::BTreeMap::new();
                for sc in &lp.span_costs {
                    let (ln, _) = byte_off_to_line_col(src, sc.span_start as usize);
                    if ln == 0 {
                        continue;
                    }
                    let e = by_line.entry(ln).or_default();
                    e.insts += sc.insts;
                    e.bytes += sc.bytes;
                    e.const_remat |= sc.has_const_remat;
                    e.spill |= sc.has_spill;
                    e.call |= sc.has_call;
                    e.check |= sc.has_check;
                }
                for &ln in rt_bounds_by_line.keys() {
                    by_line.entry(ln).or_default().bounds_guard = true;
                }
                let mut line_vec: Vec<(usize, LineAgg)> = by_line
                    .into_iter()
                    .filter(|(_, v)| {
                        v.insts > 0
                            || v.const_remat
                            || v.spill
                            || v.call
                            || v.check
                            || v.bounds_guard
                    })
                    .collect();
                line_vec.sort_by(|a, b| {
                    b.1.insts
                        .cmp(&a.1.insts)
                        .then_with(|| b.1.bytes.cmp(&a.1.bytes))
                        .then_with(|| a.0.cmp(&b.0))
                });
                if !line_vec.is_empty() {
                    let top: Vec<String> = line_vec
                        .iter()
                        .take(5)
                        .map(|(ln, agg)| {
                            let mut tags: Vec<&str> = Vec::new();
                            if agg.bounds_guard || agg.check {
                                tags.push("bounds guard");
                            }
                            if agg.const_remat {
                                tags.push("64-bit const remat");
                            }
                            if agg.spill {
                                tags.push("spill");
                            }
                            if agg.call {
                                tags.push("call");
                            }
                            if tags.is_empty() {
                                format!("L{ln}: {} insts", agg.insts)
                            } else {
                                format!("L{ln}: {} insts [{}]", agg.insts, tags.join(", "))
                            }
                        })
                        .collect();
                    println!("        {indent}top lines: {}", top.join(", "));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_filter_arm64_asm() {
        let sample = "\
__flint_entry:
  bl main
  ret
fnv1a_prefix:
  mov x6, x0
.L11:
  mul x1, x10, x7
  b .L11
  ret
main:
  ret";
        let got = filter_arm64_asm(sample, "fnv1a_prefix").expect("found");
        assert!(got.starts_with("fnv1a_prefix:"));
        assert!(got.contains(".L11:"));
        assert!(got.contains("mul x1, x10, x7"));
        assert!(!got.contains("main:"));
        assert!(!got.contains("__flint_entry:"));

        let err = filter_arm64_asm(sample, "missing_fn").unwrap_err();
        assert_eq!(err, vec!["__flint_entry", "fnv1a_prefix", "main"]);
    }

    #[test]
    fn test_filter_objdump_asm() {
        let sample = "\
Disassembly of section .text:

0000000000400390 <_start>:
  400390: 48 31 ed  xorq %rbp, %rbp

00000000004003b5 <fnv1a_prefix>:
  4003b5: 55        pushq %rbp
  4003b6: c3        retq

0000000000400400 <main>:
  400400: c3        retq
";
        let got = filter_objdump_asm(sample, "fnv1a_prefix").expect("found");
        assert!(got.starts_with("00000000004003b5 <fnv1a_prefix>:"));
        assert!(got.contains("pushq %rbp"));
        assert!(!got.contains("<main>:"));
        assert!(!got.contains("<_start>:"));

        let err = filter_objdump_asm(sample, "missing_fn").unwrap_err();
        assert_eq!(err, vec!["_start", "fnv1a_prefix", "main"]);
    }
}

