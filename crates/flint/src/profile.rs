//! Built-in causal profiler (`flint profile`) for macOS ARM64 (`sample`) and Linux x86-64 (`perf`).

#[path = "flamegraph_svg.rs"]
mod flamegraph_svg;

use crate::*;
use std::collections::BTreeMap;

/// Normalize a macOS `/usr/bin/sample` symbol like `st_parse  (in flint_prof_...) + 40` -> `st_parse`.
pub(crate) fn normalize_sample_sym(raw: &str) -> String {
    let s = raw.split("  (in ").next().unwrap_or(raw);
    let s = s.split(" (in ").next().unwrap_or(s);
    let s = s.split(" + ").next().unwrap_or(s).trim();
    s.strip_prefix('_').unwrap_or(s).to_string()
}

fn is_prof_main_wrapper(sym: &str) -> bool {
    sym == "__flint_prof_main" || sym == "_flint_prof_main"
}

fn normalize_prof_sym(sym: &str) -> &str {
    if is_prof_main_wrapper(sym) {
        "main"
    } else {
        sym
    }
}

/// Collapse synthetic repeat-loop wrapper (`main;__flint_prof_main` -> `main`) while preserving real recursion.
fn normalize_stack_frames(raw: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(raw.len());
    for sym in raw {
        if is_prof_main_wrapper(sym) {
            if out.last().map(String::as_str) != Some("main") {
                out.push("main".to_string());
            }
        } else {
            out.push(sym.clone());
        }
    }
    out
}

/// Detailed result of parsing macOS `/usr/bin/sample` `Call graph:` section.
#[derive(Debug, Default)]
pub(crate) struct SampleCallGraph {
    pub incl: BTreeMap<String, usize>,
    pub folded: BTreeMap<String, usize>,
    pub pc_samples: BTreeMap<String, Vec<(u32, usize)>>,
    pub stack_pc_samples: BTreeMap<String, Vec<(u32, usize)>>,
}

/// Extract byte offsets from a `/usr/bin/sample` line like
/// `build_tree  (in ...) + 84,108,112  [0x...]`.
pub(crate) fn parse_sample_pc_offsets(raw: &str) -> Vec<u32> {
    let Some(after_plus) = raw.rsplit(" + ").next() else {
        return Vec::new();
    };
    let Some(num_list) = after_plus.split_whitespace().next() else {
        return Vec::new();
    };
    num_list
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect()
}

/// Parse `/usr/bin/sample` `Call graph:` section with per-stack leaf PC offsets.
pub(crate) fn parse_sample_call_graph_detailed(txt: &str) -> SampleCallGraph {
    let mut res = SampleCallGraph::default();
    let Some(cg_idx) = txt.find("Call graph:") else {
        return res;
    };
    let mut stack: Vec<(usize, String, usize)> = Vec::new();
    for line in txt[cg_idx..].lines().skip(1) {
        if line.starts_with("Total number in stack") || line.starts_with("Sort by top of stack") {
            break;
        }
        // Find the first ASCII digit after the tree-drawing prefix (`    + ! : | `)
        let Some(dig_pos) = line.find(|c: char| c.is_ascii_digit()) else {
            continue;
        };
        let rest = &line[dig_pos..];
        let mut sp = rest.splitn(2, ' ');
        let Some(cnt_s) = sp.next() else { continue };
        let Some(sym_part) = sp.next() else { continue };
        let Ok(cnt) = cnt_s.parse::<usize>() else { continue };
        let sym = normalize_sample_sym(sym_part);
        if sym.is_empty() || sym.starts_with("Thread_") || sym.starts_with("???") {
            continue;
        }
        while let Some(&(top_indent, _, _)) = stack.last() {
            if top_indent >= dig_pos {
                stack.pop();
            } else {
                break;
            }
        }
        let norm = normalize_prof_sym(&sym).to_string();
        // Avoid double-counting recursive calls (or repeat wrapper `main -> __flint_prof_main`) in inclusive totals
        if !stack.iter().any(|(_, s, _)| s == &norm) {
            *res.incl.entry(norm.clone()).or_insert(0) += cnt;
        }
        stack.push((dig_pos, norm, cnt));
    }
    // Second pass: emit folded leaf stacks + leaf PC offsets (node count minus direct children's counts)
    let mut nodes: Vec<(usize, String, Vec<u32>, usize)> = Vec::new();
    for line in txt[cg_idx..].lines().skip(1) {
        if line.starts_with("Total number in stack") || line.starts_with("Sort by top of stack") {
            break;
        }
        let Some(dig_pos) = line.find(|c: char| c.is_ascii_digit()) else {
            continue;
        };
        let rest = &line[dig_pos..];
        let mut sp = rest.splitn(2, ' ');
        let (Some(cnt_s), Some(sym_part)) = (sp.next(), sp.next()) else { continue };
        let Ok(cnt) = cnt_s.parse::<usize>() else { continue };
        let sym = normalize_sample_sym(sym_part);
        if sym.is_empty() || sym.starts_with("Thread_") {
            continue;
        }
        let pc_offs = parse_sample_pc_offsets(sym_part);
        nodes.push((dig_pos, sym, pc_offs, cnt));
    }
    let mut path: Vec<(usize, String)> = Vec::new();
    for i in 0..nodes.len() {
        let (ind, ref sym, ref pc_offs, cnt) = nodes[i];
        while path.last().is_some_and(|&(pi, _)| pi >= ind) {
            path.pop();
        }
        // Sum immediate children (first deeper indent directly below `i`)
        let mut child_sum = 0usize;
        let mut child_ind: Option<usize> = None;
        for &(jind, _, _, jcnt) in nodes.iter().skip(i + 1) {
            if jind <= ind {
                break;
            }
            if child_ind.is_none() {
                child_ind = Some(jind);
            }
            if Some(jind) == child_ind {
                child_sum += jcnt;
            }
        }
        let self_cnt = cnt.saturating_sub(child_sum);
        path.push((ind, sym.clone()));
        if self_cnt > 0 {
            let raw_frames: Vec<String> = path.iter().map(|(_, s)| s.clone()).collect();
            let norm_frames = normalize_stack_frames(&raw_frames);
            let key = norm_frames.join(";");
            *res.folded.entry(key.clone()).or_insert(0) += self_cnt;
            if !pc_offs.is_empty() {
                let norm_sym = normalize_prof_sym(sym).to_string();
                let fn_entry = res.pc_samples.entry(norm_sym).or_default();
                let stack_entry = res.stack_pc_samples.entry(key).or_default();
                let n = pc_offs.len();
                let base_share = self_cnt / n;
                let rem = self_cnt % n;
                for (k, &off) in pc_offs.iter().enumerate() {
                    let w = base_share + usize::from(k < rem);
                    if w > 0 {
                        fn_entry.push((off, w));
                        stack_entry.push((off, w));
                    }
                }
            }
        }
    }
    res
}

/// Parse Linux `perf script` output with call chains into `(self_counts, incl_counts, folded_stacks)`.
#[allow(clippy::type_complexity)]
pub(crate) fn parse_perf_script(
    txt: &str,
) -> (
    BTreeMap<String, usize>,
    BTreeMap<String, usize>,
    BTreeMap<String, usize>,
) {
    let mut self_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut incl_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut folded: BTreeMap<String, usize> = BTreeMap::new();
    let mut cur_frames: Vec<String> = Vec::new();

    let flush = |frames: &mut Vec<String>,
                 self_counts: &mut BTreeMap<String, usize>,
                 incl_counts: &mut BTreeMap<String, usize>,
                 folded: &mut BTreeMap<String, usize>| {
        if frames.is_empty() {
            return;
        }
        // `perf script` emits leaf-first; reverse to root-to-leaf order.
        frames.reverse();
        let norm = normalize_stack_frames(frames);
        if let Some(leaf) = norm.last() {
            *self_counts.entry(leaf.clone()).or_insert(0) += 1;
        }
        let mut seen: Vec<&str> = Vec::new();
        for f in &norm {
            if !seen.contains(&f.as_str()) {
                seen.push(f.as_str());
                *incl_counts.entry(f.clone()).or_insert(0) += 1;
            }
        }
        let key = norm.join(";");
        *folded.entry(key).or_insert(0) += 1;
        frames.clear();
    };

    for line in txt.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush(&mut cur_frames, &mut self_counts, &mut incl_counts, &mut folded);
            continue;
        }
        let is_indented = line.starts_with(' ') || line.starts_with('\t');
        if !is_indented {
            flush(&mut cur_frames, &mut self_counts, &mut incl_counts, &mut folded);
            continue;
        }
        // Frame line format: `<hex_addr> <sym>+0x<off> (<dso>)`
        let mut parts = trimmed.split_whitespace();
        let _addr = parts.next();
        if let Some(sym_part) = parts.next() {
            let sym = sym_part.split('+').next().unwrap_or(sym_part).trim();
            if !sym.is_empty() && sym != "[unknown]" {
                cur_frames.push(sym.to_string());
            }
        }
    }
    flush(&mut cur_frames, &mut self_counts, &mut incl_counts, &mut folded);
    (self_counts, incl_counts, folded)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FoldedOutput {
    Stdout,
    File(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProfileArgs {
    file: String,
    duration_sec: u32,
    folded_out: Option<FoldedOutput>,
    svg_out: Option<String>,
    target: &'static str,
    simd_opt: String,
    prog_args: Vec<String>,
}

const PROFILE_USAGE: &str = "usage: flint profile <file> [--target arm64|x86_64-linux] [--simd sse2|avx2|avx512|auto] [--duration <sec>] [--svg <path>] [--folded [path]] [-- <args...>]";

fn print_profile_usage() {
    eprintln!(
        "{PROFILE_USAGE}\n\
         \n\
         Build and sample a Flint program with line-level heat, spills, bounds, and interactive flamegraphs.\n\
         \n\
         Options:\n\
         \t--target <arch>             Target: arm64 or x86_64-linux\n\
         \t--simd <level>              x86-64 SIMD level: sse2, avx2, avx512, or auto\n\
         \t--duration <sec>            Sampling duration in seconds (default: 1)\n\
         \t--svg <path>                Write an interactive SVG flamegraph to <path>\n\
         \t--folded [path]             Emit folded stacks to stdout or <path>\n\
         \t-- <args...>                Arguments forwarded to the profiled program\n\
         \t-h, --help                  Show this help message"
    );
}

fn parse_profile_args(args: &[String]) -> Result<ProfileArgs, String> {
    let mut file: Option<String> = None;
    let mut duration_sec: u32 = 1;
    let mut folded_out: Option<FoldedOutput> = None;
    let mut svg_out: Option<String> = None;
    let mut target: &'static str = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "x86_64-linux"
    } else {
        "arm64"
    };
    let mut simd_opt = "sse2".to_string();
    let mut prog_args: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            prog_args.extend(args[i + 1..].iter().cloned());
            break;
        } else if arg == "--target" {
            i += 1;
            let Some(t) = args.get(i) else {
                return Err("missing value for `--target`".to_string());
            };
            target = match t.as_str() {
                "arm64" => "arm64",
                "native" => target,
                "x86_64" | "x86_64-linux" | "linux" => "x86_64-linux",
                other => return Err(format!("unsupported profile target `{other}`")),
            };
        } else if arg == "--simd" {
            i += 1;
            let Some(s) = args.get(i) else {
                return Err("missing value for `--simd`".to_string());
            };
            simd_opt = s.clone();
        } else if arg == "--duration" {
            i += 1;
            if let Some(d) = args.get(i).and_then(|s| s.parse::<u32>().ok()) {
                duration_sec = d.max(1);
            } else {
                return Err("missing or invalid integer for `--duration`".to_string());
            }
        } else if let Some(p) = arg.strip_prefix("--svg=") {
            if p.is_empty() {
                return Err("missing path for `--svg`".to_string());
            }
            svg_out = Some(p.to_string());
        } else if arg == "--svg" {
            i += 1;
            let Some(p) = args.get(i) else {
                return Err("missing path for `--svg <path>`".to_string());
            };
            if p == "--" || p.starts_with('-') {
                return Err("missing path for `--svg <path>`".to_string());
            }
            svg_out = Some(p.clone());
        } else if let Some(p) = arg.strip_prefix("--folded=") {
            if p.is_empty() || p == "-" {
                folded_out = Some(FoldedOutput::Stdout);
            } else {
                folded_out = Some(FoldedOutput::File(p.to_string()));
            }
        } else if arg == "--folded" {
            // Support both `--folded <path>` and legacy bare `--folded` (stdout).
            if let Some(next) = args.get(i + 1) {
                if next == "-" {
                    i += 1;
                    folded_out = Some(FoldedOutput::Stdout);
                } else if !next.starts_with('-') {
                    // Disambiguate legacy `flint profile --folded foo.fl` (no second `.fl` file)
                    let has_later_fl_file = args[i + 2..]
                        .iter()
                        .take_while(|a| a.as_str() != "--")
                        .any(|a| !a.starts_with('-') && a.ends_with(".fl"));
                    if file.is_none() && next.ends_with(".fl") && !has_later_fl_file {
                        folded_out = Some(FoldedOutput::Stdout);
                    } else {
                        i += 1;
                        folded_out = Some(FoldedOutput::File(next.clone()));
                    }
                } else {
                    folded_out = Some(FoldedOutput::Stdout);
                }
            } else {
                folded_out = Some(FoldedOutput::Stdout);
            }
        } else if !arg.starts_with('-') && file.is_none() {
            file = Some(args[i].clone());
        } else {
            prog_args.push(args[i].clone());
        }
        i += 1;
    }

    let Some(file) = file else {
        return Err(PROFILE_USAGE.to_string());
    };
    Ok(ProfileArgs {
        file,
        duration_sec,
        folded_out,
        svg_out,
        target,
        simd_opt,
        prog_args,
    })
}

fn map_pc_samples_to_lines(
    samples: &[(u32, usize)],
    pc_span_map: &[(u32, u32)],
    src: &str,
) -> Vec<(usize, usize)> {
    if samples.is_empty() || pc_span_map.is_empty() {
        return Vec::new();
    }
    let mut by_line: BTreeMap<usize, usize> = BTreeMap::new();
    for &(off, scnt) in samples {
        let pos = pc_span_map.partition_point(|&(pc, _)| pc <= off);
        if pos > 0 {
            let span_start = pc_span_map[pos - 1].1 as usize;
            let (ln, _) = byte_off_to_line_col(src, span_start);
            if ln > 0 {
                *by_line.entry(ln).or_insert(0) += scnt;
            }
        }
    }
    let mut out: Vec<(usize, usize)> = by_line.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

fn build_fn_meta_map(
    cg_map: &BTreeMap<String, flint_arm64::FnCodegenReport>,
    fn_reports: &BTreeMap<String, flint_ir::FnOptReport>,
    pc_maps: &BTreeMap<String, Vec<(u32, u32)>>,
    pc_samples: &BTreeMap<String, Vec<(u32, usize)>>,
    src: &str,
) -> BTreeMap<String, flamegraph_svg::FnMeta> {
    let src_lines: Vec<&str> = src.lines().collect();
    let mut meta: BTreeMap<String, flamegraph_svg::FnMeta> = BTreeMap::new();
    for (fname, cg) in cg_map {
        let opt = fn_reports.get(fname);
        let span_map = pc_maps
            .get(fname)
            .map(Vec::as_slice)
            .unwrap_or(&cg.pc_span_map);
        let hot_lines: Vec<(usize, usize, String)> = pc_samples
            .get(fname)
            .map(|ps| {
                map_pc_samples_to_lines(ps, span_map, src)
                    .into_iter()
                    .map(|(ln, c)| {
                        let snip = src_lines
                            .get(ln.saturating_sub(1))
                            .copied()
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        (ln, c, snip)
                    })
                    .collect()
            })
            .unwrap_or_default();
        meta.insert(
            fname.clone(),
            flamegraph_svg::FnMeta {
                is_flint_fn: true,
                frame_bytes: Some(cg.frame_bytes),
                code_bytes: Some(cg.code_bytes),
                spilled_slots: cg.spilled_slots,
                spilled_vals: cg.spilled_vals,
                static_bounds: opt.map(|o| o.static_bounds).unwrap_or(0),
                runtime_bounds: opt.map(|o| o.runtime_bounds).unwrap_or(0),
                hot_lines,
            },
        );
    }
    for (fname, opt) in fn_reports {
        meta.entry(fname.clone()).or_insert_with(|| flamegraph_svg::FnMeta {
            is_flint_fn: true,
            static_bounds: opt.static_bounds,
            runtime_bounds: opt.runtime_bounds,
            ..flamegraph_svg::FnMeta::default()
        });
    }
    meta
}

fn build_stack_samples(
    folded: &BTreeMap<String, usize>,
    stack_pc_samples: &BTreeMap<String, Vec<(u32, usize)>>,
    pc_maps: &BTreeMap<String, Vec<(u32, u32)>>,
    cg_map: &BTreeMap<String, flint_arm64::FnCodegenReport>,
    src: &str,
) -> Vec<flamegraph_svg::StackSample> {
    let src_lines: Vec<&str> = src.lines().collect();
    let mut out = Vec::with_capacity(folded.len());
    for (stack_key, &count) in folded {
        if count == 0 {
            continue;
        }
        let frames: Vec<String> = stack_key
            .split(';')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        let mut hot_lines = Vec::new();
        if let Some(leaf) = frames.last() {
            if let Some(leaf_pcs) = stack_pc_samples.get(stack_key) {
                let span_map = pc_maps
                    .get(leaf)
                    .map(Vec::as_slice)
                    .or_else(|| cg_map.get(leaf).map(|c| c.pc_span_map.as_slice()));
                if let Some(sm) = span_map {
                    let mapped = map_pc_samples_to_lines(leaf_pcs, sm, src);
                    for (ln, c) in mapped {
                        let snip = src_lines
                            .get(ln.saturating_sub(1))
                            .copied()
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        hot_lines.push((ln, c, snip));
                    }
                }
            }
        }
        out.push(flamegraph_svg::StackSample {
            frames,
            count,
            hot_lines,
        });
    }
    out
}

fn write_folded_stacks(
    folded: &BTreeMap<String, usize>,
    out: &FoldedOutput,
) -> Result<(usize, usize), String> {
    let mut buf = String::new();
    let mut total_samples = 0usize;
    let mut stack_count = 0usize;
    for (stack, &cnt) in folded {
        if cnt == 0 {
            continue;
        }
        buf.push_str(stack);
        buf.push(' ');
        buf.push_str(&cnt.to_string());
        buf.push('\n');
        total_samples += cnt;
        stack_count += 1;
    }
    match out {
        FoldedOutput::Stdout => {
            print!("{buf}");
        }
        FoldedOutput::File(path) => {
            std::fs::write(path, &buf)
                .map_err(|e| format!("error writing folded stacks to `{path}`: {e}"))?;
        }
    }
    Ok((total_samples, stack_count))
}

#[allow(clippy::too_many_arguments)]
fn write_svg_flamegraph(
    svg_path: &str,
    file: &str,
    arch_label: &str,
    wall_ms: f64,
    repeat_count: u64,
    folded: &BTreeMap<String, usize>,
    stack_pc_samples: &BTreeMap<String, Vec<(u32, usize)>>,
    pc_samples: &BTreeMap<String, Vec<(u32, usize)>>,
    pc_maps: &BTreeMap<String, Vec<(u32, u32)>>,
    cg_map: &BTreeMap<String, flint_arm64::FnCodegenReport>,
    fn_reports: &BTreeMap<String, flint_ir::FnOptReport>,
    src: &str,
) -> Result<(usize, usize), String> {
    let fn_meta = build_fn_meta_map(cg_map, fn_reports, pc_maps, pc_samples, src);
    let stack_samples = build_stack_samples(folded, stack_pc_samples, pc_maps, cg_map, src);
    let total_samples: usize = stack_samples.iter().map(|s| s.count).sum();
    let file_name = Path::new(file)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(file);
    let loop_note = if repeat_count > 1 {
        format!(", {repeat_count}x loop")
    } else {
        String::new()
    };
    let cfg = flamegraph_svg::FlamegraphConfig {
        title: format!(
            "Flint Flamegraph — {file_name} ({total_samples} samples, {wall_ms:.2} ms)"
        ),
        subtitle: format!("{file} • {arch_label}{loop_note}"),
        ..flamegraph_svg::FlamegraphConfig::default()
    };
    let (svg, rendered_samples, frame_count) =
        flamegraph_svg::render_flamegraph_svg(&stack_samples, &fn_meta, &cfg);
    std::fs::write(svg_path, svg)
        .map_err(|e| format!("error writing SVG flamegraph to `{svg_path}`: {e}"))?;
    Ok((rendered_samples, frame_count))
}

pub(crate) fn cmd_profile(args: &[String]) -> i32 {
    if args
        .iter()
        .take_while(|a| a.as_str() != "--")
        .any(|a| a == "--help" || a == "-h")
    {
        print_profile_usage();
        return 0;
    }
    let parsed = match parse_profile_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let file = parsed.file.as_str();
    let duration_sec = parsed.duration_sec;
    let folded_out = parsed.folded_out;
    let svg_out = parsed.svg_out;
    let target = parsed.target;
    let simd_opt = parsed.simd_opt.as_str();
    let prog_args = parsed.prog_args;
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
    let t0 = Instant::now();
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
    let stem = Path::new(file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("flint_prof");

    if target == "x86_64-linux" {
        let art = match compile_ssa_x86_64(&ssa) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("x86-64 codegen error: {e}");
                return 1;
            }
        };
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let cg_map: std::collections::BTreeMap<String, flint_arm64::FnCodegenReport> = art
            .fn_codegen
            .into_iter()
            .map(|(k, v)| (k, x64_codegen_to_rep(v)))
            .collect();
        let tmp = std::env::temp_dir();
        let pid = std::process::id();
        let work_dir = tmp.join(format!("flint_prof_x64_{pid}_{stem}"));
        let _ = std::fs::remove_dir_all(&work_dir);
        let _ = std::fs::create_dir_all(&work_dir);
        let bin_p = work_dir.join(stem);
        if let Err(e) = std::fs::write(&bin_p, &art.binary) {
            eprintln!("error writing temp ELF: {e}");
            return 1;
        }
        let _ = std::fs::set_permissions(&bin_p, std::fs::Permissions::from_mode(0o755));

        let t_run = Instant::now();
        let run_res = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            Command::new(&bin_p).args(&prog_args).output()
        } else {
            Command::new("docker")
                .args([
                    "run",
                    "--rm",
                    "--platform",
                    "linux/amd64",
                    "-v",
                    &format!("{}:/work:ro", work_dir.display()),
                    "debian:bookworm-slim",
                    &format!("/work/{stem}"),
                ])
                .args(&prog_args)
                .output()
        };
        let wall_ms = t_run.elapsed().as_secs_f64() * 1000.0;

        // Native Linux x86-64: attempt `perf record -F 999 -g --call-graph fp` + `perf script`
        let mut sampled_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut perf_incl: BTreeMap<String, usize> = BTreeMap::new();
        let mut perf_folded: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_samples: usize = 0;
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            let perf_data = work_dir.join("perf.data");
            if Command::new("perf")
                .args([
                    "record",
                    "-F",
                    "999",
                    "-g",
                    "--call-graph",
                    "fp",
                    "-o",
                    perf_data.to_str().unwrap(),
                    "--",
                    bin_p.to_str().unwrap(),
                ])
                .args(&prog_args)
                .output()
                .is_ok_and(|o| o.status.success())
            {
                if let Ok(sc) = Command::new("perf")
                    .args(["script", "-i", perf_data.to_str().unwrap()])
                    .output()
                {
                    let txt = String::from_utf8_lossy(&sc.stdout);
                    let (self_c, incl_c, folded_c) = parse_perf_script(&txt);
                    sampled_counts = self_c;
                    perf_incl = incl_c;
                    perf_folded = folded_c;
                    total_samples = perf_folded.values().copied().sum();
                }
            }
        }
        let _ = std::fs::remove_dir_all(&work_dir);

        if let Some(ref f_out) = folded_out {
            match write_folded_stacks(&perf_folded, f_out) {
                Ok((n_samples, n_stacks)) => {
                    if let FoldedOutput::File(path) = f_out {
                        println!("Wrote folded stacks to {path} ({n_samples} samples, {n_stacks} stacks)");
                    }
                }
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            }
        }
        if let Some(ref svg_path) = svg_out {
            let empty_pcs: BTreeMap<String, Vec<(u32, usize)>> = BTreeMap::new();
            let empty_maps: BTreeMap<String, Vec<(u32, u32)>> = BTreeMap::new();
            match write_svg_flamegraph(
                svg_path,
                file,
                "x86_64-linux",
                wall_ms,
                1,
                &perf_folded,
                &empty_pcs,
                &empty_pcs,
                &empty_maps,
                &cg_map,
                &ssa.fn_reports,
                &src,
            ) {
                Ok((n_samples, n_frames)) => {
                    println!("Wrote interactive flamegraph SVG to {svg_path} ({n_samples} samples, {n_frames} frames)");
                }
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            }
        }
        if matches!(folded_out, Some(FoldedOutput::Stdout)) {
            return 0;
        }

        let status_note = match run_res {
            Ok(o) if o.status.success() => format!("{wall_ms:.2} ms wall"),
            Ok(o) => format!("exited {:?} ({wall_ms:.2} ms)", o.status.code()),
            Err(_) => "not executed locally".to_string(),
        };
        println!(
            "Flint Profile [x86_64-linux] `{file}` (build {build_ms:.2} ms, {status_note}, {} ELF64 .symtab fns, {} B code):",
            cg_map.len(),
            art.code_bytes
        );
        let mut names: Vec<String> = cg_map.keys().cloned().collect();
        if total_samples > 0 {
            names.sort_by(|a, b| {
                sampled_counts
                    .get(b)
                    .copied()
                    .unwrap_or(0)
                    .cmp(&sampled_counts.get(a).copied().unwrap_or(0))
                    .then_with(|| cg_map[b].code_bytes.cmp(&cg_map[a].code_bytes))
            });
        } else {
            names.sort_by(|a, b| {
                cg_map[b]
                    .code_bytes
                    .cmp(&cg_map[a].code_bytes)
                    .then_with(|| a.cmp(b))
            });
        }
        for fname in names.iter().take(12) {
            let pct_hdr = if total_samples > 0 {
                let c = sampled_counts.get(fname).copied().unwrap_or(0);
                let inc = perf_incl.get(fname).copied().unwrap_or(c).max(c);
                let p_self = (c as f64) * 100.0 / (total_samples as f64);
                let p_incl = ((inc as f64) * 100.0 / (total_samples as f64)).min(100.0);
                Some((p_self, p_incl))
            } else {
                None
            };
            print_fn_perf_diag(
                fname,
                ssa.fn_reports.get(fname),
                cg_map.get(fname),
                &checked.bounds_sites,
                &src,
                pct_hdr,
                None,
                true,
            );
        }
        return 0;
    }
    let art = match compile_ssa_arm64(&ssa, stem) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("arm64 codegen error: {e}");
            return 1;
        }
    };
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let bin_p = tmp.join(format!("flint_prof_{pid}_{stem}"));
    let sample_p = tmp.join(format!("flint_prof_{pid}_{stem}.sample.txt"));
    if let Err(e) = std::fs::write(&bin_p, &art.binary) {
        eprintln!("error writing temp binary: {e}");
        return 1;
    }
    let _ = std::fs::set_permissions(&bin_p, std::fs::Permissions::from_mode(0o755));

    // Warmup run (absorbs macOS AMFI first-launch verification of newly signed Mach-O),
    // then time a 2nd run to get true runtime so the repeat wrapper targets ~1.5s of pure CPU work.
    let Ok(warm_out) = Command::new(&bin_p).args(&prog_args).output() else {
        let _ = std::fs::remove_file(&bin_p);
        eprintln!("failed to execute `{}`", bin_p.display());
        return 1;
    };
    if !warm_out.status.success() {
        let _ = std::fs::remove_file(&bin_p);
        eprintln!("program exited with {:?}", warm_out.status);
        return 1;
    }
    let t_run = Instant::now();
    let _ = Command::new(&bin_p).args(&prog_args).output();
    let single_ms = t_run.elapsed().as_secs_f64() * 1000.0;

    let repeat_n: u64 = if single_ms < 500.0 {
        ((duration_sec as f64 * 1600.0) / single_ms.max(1.0))
            .round()
            .clamp(2.0, 4000.0) as u64
    } else {
        1
    };

    let mut actual_repeats: u64 = 1;
    let mut prof_pc_maps: BTreeMap<String, Vec<(u32, u32)>> = BTreeMap::new();
    if repeat_n > 1 {
        let mut prof_ssa = ssa.clone();
        if let Some(m) = prof_ssa.funcs.iter_mut().find(|f| f.name == "main") {
            let ret_ty = m.ret;
            let orig_params = m.params.clone();
            if orig_params.is_empty() {
                use flint_ir::{
                    BlockId, InlineHint, SlotId, SsaBinOp, SsaBlock, SsaFn, SsaInst, SsaTy,
                    Terminator, ValId,
                };
                let uses_path = m
                    .blocks
                    .iter()
                    .any(|b| b.insts.iter().any(|i| matches!(i, SsaInst::ArgvPath { .. })));
                let uses_threads = m
                    .blocks
                    .iter()
                    .any(|b| b.insts.iter().any(|i| matches!(i, SsaInst::ArgvThreads { .. })));

                m.name = "__flint_prof_main".to_string();
                m.export_name = None;

                // Forward `ArgvPath` / `ArgvThreads` as explicit parameters to `__flint_prof_main`!
                let mut call_param_tys: Vec<SsaTy> = Vec::new();
                let mut entry_prefix: Vec<SsaInst> = Vec::new();
                let mut path_slot: Option<SlotId> = None;
                let mut thr_slot: Option<SlotId> = None;
                if uses_path {
                    let pv = ValId(m.next_val);
                    m.next_val += 1;
                    let ps = SlotId(m.slots.len() as u32);
                    m.slots.push(SsaTy::Ptr);
                    m.params.push(("__prof_path".to_string(), SsaTy::Ptr));
                    m.blocks[0].params.push((pv, SsaTy::Ptr));
                    entry_prefix.push(SsaInst::SlotStore { slot: ps, val: pv });
                    path_slot = Some(ps);
                    call_param_tys.push(SsaTy::Ptr);
                }
                if uses_threads {
                    let tv = ValId(m.next_val);
                    m.next_val += 1;
                    let ts = SlotId(m.slots.len() as u32);
                    m.slots.push(SsaTy::I64);
                    m.params.push(("__prof_threads".to_string(), SsaTy::I64));
                    m.blocks[0].params.push((tv, SsaTy::I64));
                    entry_prefix.push(SsaInst::SlotStore { slot: ts, val: tv });
                    thr_slot = Some(ts);
                    call_param_tys.push(SsaTy::I64);
                }
                if !entry_prefix.is_empty() {
                    m.blocks[0].insts.splice(0..0, entry_prefix);
                    for blk in &mut m.blocks {
                        for inst in &mut blk.insts {
                            if let SsaInst::ArgvPath { dst } = *inst {
                                if let Some(ps) = path_slot {
                                    *inst = SsaInst::SlotLoad { dst, slot: ps, ty: SsaTy::Ptr };
                                }
                            } else if let SsaInst::ArgvThreads { dst } = *inst {
                                if let Some(ts) = thr_slot {
                                    *inst = SsaInst::SlotLoad { dst, slot: ts, ty: SsaTy::I64 };
                                }
                            }
                        }
                    }
                }

                let mut nv = 0u32;
                let mut mk_val = || {
                    let v = ValId(nv);
                    nv += 1;
                    v
                };
                let iv_slot = SlotId(0);
                let lim_slot = SlotId(1);
                let mut slots = vec![SsaTy::I64, SsaTy::I64];
                let ret_slot = if ret_ty != SsaTy::Void {
                    let s = SlotId(slots.len() as u32);
                    slots.push(ret_ty);
                    Some(s)
                } else {
                    None
                };
                let w_path_slot = if uses_path {
                    let s = SlotId(slots.len() as u32);
                    slots.push(SsaTy::Ptr);
                    Some(s)
                } else {
                    None
                };
                let w_thr_slot = if uses_threads {
                    let s = SlotId(slots.len() as u32);
                    slots.push(SsaTy::I64);
                    Some(s)
                } else {
                    None
                };

                let v0 = mk_val();
                let vlim = mk_val();
                let mut b0_insts = vec![
                    SsaInst::ConstI64 { dst: v0, val: 0 },
                    SsaInst::ConstI64 { dst: vlim, val: repeat_n },
                    SsaInst::SlotStore { slot: iv_slot, val: v0 },
                    SsaInst::SlotStore { slot: lim_slot, val: vlim },
                ];
                if let Some(ps) = w_path_slot {
                    let vp = mk_val();
                    b0_insts.push(SsaInst::ArgvPath { dst: vp });
                    b0_insts.push(SsaInst::SlotStore { slot: ps, val: vp });
                }
                if let Some(ts) = w_thr_slot {
                    let vt = mk_val();
                    b0_insts.push(SsaInst::ArgvThreads { dst: vt });
                    b0_insts.push(SsaInst::SlotStore { slot: ts, val: vt });
                }
                let b0 = SsaBlock {
                    id: BlockId(0),
                    params: Vec::new(),
                    insts: b0_insts,
                    term: Terminator::Jump { target: BlockId(1), args: Vec::new() },
                    is_loop_header: false,
                    inline_exit: None,
                };

                let vi = mk_val();
                let vl = mk_val();
                let vcmp = mk_val();
                let b1 = SsaBlock {
                    id: BlockId(1),
                    params: Vec::new(),
                    insts: vec![
                        SsaInst::SlotLoad { dst: vi, slot: iv_slot, ty: SsaTy::I64 },
                        SsaInst::SlotLoad { dst: vl, slot: lim_slot, ty: SsaTy::I64 },
                        SsaInst::BinOp { dst: vcmp, op: SsaBinOp::Lt, lhs: vi, rhs: vl },
                    ],
                    term: Terminator::Branch {
                        cond: vcmp,
                        then_bb: BlockId(2),
                        then_args: Vec::new(),
                        else_bb: BlockId(3),
                        else_args: Vec::new(),
                    },
                    is_loop_header: true,
                    inline_exit: None,
                };

                let mut b2_insts: Vec<SsaInst> = Vec::new();
                let mut call_args: Vec<ValId> = Vec::new();
                if let Some(ps) = w_path_slot {
                    let vp = mk_val();
                    b2_insts.push(SsaInst::SlotLoad { dst: vp, slot: ps, ty: SsaTy::Ptr });
                    call_args.push(vp);
                }
                if let Some(ts) = w_thr_slot {
                    let vt = mk_val();
                    b2_insts.push(SsaInst::SlotLoad { dst: vt, slot: ts, ty: SsaTy::I64 });
                    call_args.push(vt);
                }
                let _ = call_param_tys;
                let call_dst = if ret_ty != SsaTy::Void { Some(mk_val()) } else { None };
                b2_insts.push(SsaInst::Call {
                    dst: call_dst,
                    callee: "__flint_prof_main".to_string(),
                    args: call_args,
                    ret_ty,
                });
                if let (Some(rv), Some(rs)) = (call_dst, ret_slot) {
                    b2_insts.push(SsaInst::SlotStore { slot: rs, val: rv });
                }
                let vi2 = mk_val();
                let v1 = mk_val();
                let vi_next = mk_val();
                b2_insts.push(SsaInst::SlotLoad { dst: vi2, slot: iv_slot, ty: SsaTy::I64 });
                b2_insts.push(SsaInst::ConstI64 { dst: v1, val: 1 });
                b2_insts.push(SsaInst::BinOp {
                    dst: vi_next,
                    op: SsaBinOp::Add,
                    lhs: vi2,
                    rhs: v1,
                });
                b2_insts.push(SsaInst::SlotStore { slot: iv_slot, val: vi_next });
                let b2 = SsaBlock {
                    id: BlockId(2),
                    params: Vec::new(),
                    insts: b2_insts,
                    term: Terminator::Jump { target: BlockId(1), args: Vec::new() },
                    is_loop_header: false,
                    inline_exit: None,
                };

                let (b3_insts, b3_term) = if let Some(rs) = ret_slot {
                    let vr = mk_val();
                    (
                        vec![SsaInst::SlotLoad { dst: vr, slot: rs, ty: ret_ty }],
                        Terminator::Return(Some(vr)),
                    )
                } else {
                    (Vec::new(), Terminator::Return(None))
                };
                let b3 = SsaBlock {
                    id: BlockId(3),
                    params: Vec::new(),
                    insts: b3_insts,
                    term: b3_term,
                    is_loop_header: false,
                    inline_exit: None,
                };

                prof_ssa.funcs.push(SsaFn {
                    name: "main".to_string(),
                    export_name: Some("main".to_string()),
                    params: Vec::new(),
                    ret: ret_ty,
                    slots,
                    inline_hint: InlineHint::Never,
                    c_abi: None,
                    blocks: vec![b0, b1, b2, b3],
                    next_val: nv,
                });
                if let Ok(prof_art) = compile_ssa_arm64(&prof_ssa, stem) {
                    let _ = std::fs::write(&bin_p, &prof_art.binary);
                    let _ = std::fs::set_permissions(&bin_p, std::fs::Permissions::from_mode(0o755));
                    for (fname, cg) in &prof_art.fn_codegen {
                        let key = if is_prof_main_wrapper(fname) {
                            "main".to_string()
                        } else if fname == "main" {
                            // Skip synthetic wrapper's PC map so `__flint_prof_main` owns `"main"`
                            continue;
                        } else {
                            fname.clone()
                        };
                        prof_pc_maps.insert(key, cg.pc_span_map.clone());
                    }
                    actual_repeats = repeat_n;
                }
            }
        }
    }

    let mut self_counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut total_samples: usize = 0;
    let Ok(mut child) = Command::new(&bin_p)
        .args(&prog_args)
        .stdout(process::Stdio::null())
        .stderr(process::Stdio::null())
        .spawn()
    else {
        let _ = std::fs::remove_file(&bin_p);
        return 1;
    };
    let child_pid = child.id().to_string();
    let dur_str = duration_sec.to_string();
    let _ = Command::new("/usr/bin/sample")
        .args([&child_pid, &dur_str, "1", "-mayDie", "-file", sample_p.to_str().unwrap()])
        .stdout(process::Stdio::null())
        .stderr(process::Stdio::null())
        .status();
    let _ = child.wait();

    let mut incl_counts = BTreeMap::new();
    let mut folded_stacks = BTreeMap::new();
    let mut pc_samples = BTreeMap::new();
    let mut stack_pc_samples = BTreeMap::new();
    if let Ok(txt) = std::fs::read_to_string(&sample_p) {
        let parsed_cg = parse_sample_call_graph_detailed(&txt);
        incl_counts = parsed_cg.incl;
        folded_stacks = parsed_cg.folded;
        pc_samples = parsed_cg.pc_samples;
        stack_pc_samples = parsed_cg.stack_pc_samples;
        if let Some(idx) = txt.find("Sort by top of stack") {
            for line in txt[idx..].lines().skip(1) {
                let t = line.trim();
                if t.is_empty() || t.starts_with("Binary images") {
                    break;
                }
                let mut parts = t.rsplitn(2, char::is_whitespace);
                if let (Some(cnt_s), Some(rest)) = (parts.next(), parts.next()) {
                    if let Ok(cnt) = cnt_s.trim().parse::<usize>() {
                        let sym = normalize_sample_sym(rest.trim());
                        let sym = normalize_prof_sym(&sym).to_string();
                        *self_counts.entry(sym).or_insert(0) += cnt;
                        total_samples += cnt;
                    }
                }
            }
        }
    }
    let _ = std::fs::remove_file(&sample_p);
    let _ = std::fs::remove_file(&bin_p);

    if total_samples == 0 && !folded_stacks.is_empty() {
        for (stack, &cnt) in &folded_stacks {
            if let Some(leaf) = stack.rsplit(';').next() {
                *self_counts.entry(leaf.to_string()).or_insert(0) += cnt;
                total_samples += cnt;
            }
        }
    }

    if let Some(ref f_out) = folded_out {
        match write_folded_stacks(&folded_stacks, f_out) {
            Ok((n_samples, n_stacks)) => {
                if let FoldedOutput::File(path) = f_out {
                    println!("Wrote folded stacks to {path} ({n_samples} samples, {n_stacks} stacks)");
                }
            }
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    }

    if let Some(ref svg_path) = svg_out {
        match write_svg_flamegraph(
            svg_path,
            file,
            "ARM64",
            single_ms,
            actual_repeats,
            &folded_stacks,
            &stack_pc_samples,
            &pc_samples,
            &prof_pc_maps,
            &art.fn_codegen,
            &ssa.fn_reports,
            &src,
        ) {
            Ok((n_samples, n_frames)) => {
                println!(
                    "Wrote interactive flamegraph SVG to {svg_path} ({n_samples} samples, {n_frames} frames)"
                );
            }
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    }

    if matches!(folded_out, Some(FoldedOutput::Stdout)) {
        return 0;
    }

    println!(
        "Profile `{file}` (build {build_ms:.2} ms, single run {single_ms:.2} ms, {actual_repeats}x loop, {total_samples} PC samples):"
    );
    if total_samples == 0 {
        println!("  (no samples captured — program ran too fast; increase workload or use `--duration`)");
        return 0;
    }
    let mut ranked: Vec<(String, usize)> = self_counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    println!("   Self%   Incl%  Samples  Flamegraph            Symbol");
    println!("  ------  ------  -------  --------------------  ------------------------------------");
    for (sym, cnt) in ranked.iter().take(15) {
        let self_pct = (*cnt as f64) * 100.0 / (total_samples as f64);
        let inc_cnt = incl_counts
            .get(sym)
            .or_else(|| if sym == "main" { incl_counts.get("__flint_prof_main") } else { None })
            .copied()
            .unwrap_or(*cnt)
            .max(*cnt);
        let incl_pct = ((inc_cnt as f64) * 100.0 / (total_samples as f64)).min(100.0);
        let bar_len = ((self_pct / 100.0) * 20.0).round().clamp(0.0, 20.0) as usize;
        let bar = format!("{}{}", "#".repeat(bar_len), ".".repeat(20 - bar_len));
        println!(
            "  {:>5.1}%  {:>5.1}%  {:>7}  [{bar}]  {}",
            self_pct, incl_pct, cnt, sym
        );
    }

    // Print causal compiler diagnostics for the top hot Flint functions (zero objdump needed!)
    let mut printed_hdr = false;
    let mut diag_shown = 0usize;
    for (sym, cnt) in &ranked {
        if diag_shown >= 8 {
            break;
        }
        let Some(cg) = art.fn_codegen.get(sym) else {
            continue;
        };
        if !printed_hdr {
            println!("\nHotspot Compiler Diagnostics (predictable floor — no objdump needed):");
            printed_hdr = true;
        }
        let self_pct = (*cnt as f64) * 100.0 / (total_samples as f64);
        let inc_cnt = incl_counts
            .get(sym)
            .or_else(|| if sym == "main" { incl_counts.get("__flint_prof_main") } else { None })
            .copied()
            .unwrap_or(*cnt)
            .max(*cnt);
        let incl_pct = ((inc_cnt as f64) * 100.0 / (total_samples as f64)).min(100.0);
        let mut hot_lines_vec: Vec<(usize, usize, f64)> = Vec::new();
        if let Some(samples) = pc_samples.get(sym) {
            let span_map = prof_pc_maps
                .get(sym)
                .map(Vec::as_slice)
                .unwrap_or(&cg.pc_span_map);
            hot_lines_vec = map_pc_samples_to_lines(samples, span_map, &src)
                .into_iter()
                .map(|(ln, c)| (ln, c, (c as f64) * 100.0 / (total_samples as f64)))
                .collect();
        }
        print_fn_perf_diag(
            sym,
            ssa.fn_reports.get(sym),
            Some(cg),
            &checked.bounds_sites,
            &src,
            Some((self_pct, incl_pct)),
            Some(&hot_lines_vec),
            false,
        );
        diag_shown += 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parse_profile_args_svg_and_folded_variants() {
        let p = parse_profile_args(&s(&["--svg", "out.svg", "examples/bench_fp_simd.fl", "--", "42"]))
            .unwrap();
        assert_eq!(p.file, "examples/bench_fp_simd.fl");
        assert_eq!(p.svg_out.as_deref(), Some("out.svg"));
        assert_eq!(p.folded_out, None);
        assert_eq!(p.prog_args, s(&["42"]));

        let p2 = parse_profile_args(&s(&[
            "foo.fl",
            "--svg=flame.svg",
            "--folded",
            "stacks.folded",
            "--duration",
            "3",
        ]))
        .unwrap();
        assert_eq!(p2.file, "foo.fl");
        assert_eq!(p2.svg_out.as_deref(), Some("flame.svg"));
        assert_eq!(
            p2.folded_out,
            Some(FoldedOutput::File("stacks.folded".to_string()))
        );
        assert_eq!(p2.duration_sec, 3);

        // Legacy bare `--folded` before or after the `.fl` file -> stdout
        let p3 = parse_profile_args(&s(&["foo.fl", "--folded"])).unwrap();
        assert_eq!(p3.folded_out, Some(FoldedOutput::Stdout));

        let p4 = parse_profile_args(&s(&["--folded", "foo.fl"])).unwrap();
        assert_eq!(p4.file, "foo.fl");
        assert_eq!(p4.folded_out, Some(FoldedOutput::Stdout));

        // `--folded <path> foo.fl` -> file output
        let p5 = parse_profile_args(&s(&["--folded", "out.folded", "foo.fl"])).unwrap();
        assert_eq!(p5.file, "foo.fl");
        assert_eq!(
            p5.folded_out,
            Some(FoldedOutput::File("out.folded".to_string()))
        );

        // Missing path for `--svg`
        assert!(parse_profile_args(&s(&["--svg"])).is_err());
        assert!(parse_profile_args(&s(&["foo.fl", "--svg"])).is_err());
    }

    #[test]
    fn parse_sample_call_graph_normalizes_repeat_wrapper_and_tracks_stack_pcs() {
        let sample_txt = "\
Call graph:
    100 Thread_12345   DispatchQueue_1: com.apple.main-thread
      100 start  (in dyld) + 2840  [0x190000000]
        100 main  (in flint_prof_1) + 44  [0x100001000]
          95 __flint_prof_main  (in flint_prof_1) + 120  [0x100001100]
            60 dot_f32xN  (in flint_prof_1) + 84,108  [0x100001200]
            35 dot_f32_scalar  (in flint_prof_1) + 40  [0x100001300]
          5 _platform_memset  (in libsystem_platform.dylib) + 16  [0x190000500]
Total number in stack (recursive counted multiple, when >=5):
";
        let cg = parse_sample_call_graph_detailed(sample_txt);
        assert_eq!(cg.incl.get("main"), Some(&100));
        assert_eq!(cg.incl.get("dot_f32xN"), Some(&60));
        assert_eq!(cg.folded.get("start;main;dot_f32xN"), Some(&60));
        assert_eq!(cg.folded.get("start;main;dot_f32_scalar"), Some(&35));
        assert_eq!(cg.folded.get("start;main;platform_memset"), Some(&5));
        // Per-stack PC offsets preserved cleanly
        let pcs = cg.stack_pc_samples.get("start;main;dot_f32xN").unwrap();
        assert_eq!(pcs, &vec![(84, 30), (108, 30)]);
    }

    #[test]
    fn parse_perf_script_folds_stacks_root_to_leaf() {
        let perf_txt = "\
bench 1234 100.000:   1000000 cycles:
\t401234 dot_f32xN+0x34 (/tmp/bench)
\t401100 rmsnorm+0x20 (/tmp/bench)
\t401000 main+0x10 (/tmp/bench)

bench 1234 100.001:   1000000 cycles:
\t401234 dot_f32xN+0x40 (/tmp/bench)
\t401100 rmsnorm+0x20 (/tmp/bench)
\t401000 main+0x10 (/tmp/bench)
";
        let (self_c, incl_c, folded) = parse_perf_script(perf_txt);
        assert_eq!(self_c.get("dot_f32xN"), Some(&2));
        assert_eq!(incl_c.get("main"), Some(&2));
        assert_eq!(incl_c.get("rmsnorm"), Some(&2));
        assert_eq!(folded.get("main;rmsnorm;dot_f32xN"), Some(&2));
    }

    #[test]
    fn stack_samples_attach_leaf_hot_lines_from_pc_span_map() {
        let src = "fn dot() {\n  let x = a[i]\n  acc = acc + x\n}\n";
        let line2_off = src.find("let x").unwrap() as u32;
        let line3_off = src.find("acc =").unwrap() as u32;

        let mut folded = BTreeMap::new();
        folded.insert("start;main;dot".to_string(), 40);

        let mut stack_pcs = BTreeMap::new();
        stack_pcs.insert("start;main;dot".to_string(), vec![(16, 15), (32, 25)]);

        let mut pc_maps = BTreeMap::new();
        pc_maps.insert("dot".to_string(), vec![(0, line2_off), (24, line3_off)]);

        let cg_map = BTreeMap::new();
        let samples = build_stack_samples(&folded, &stack_pcs, &pc_maps, &cg_map, src);
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].count, 40);
        assert_eq!(
            samples[0].hot_lines,
            vec![
                (3, 25, "acc = acc + x".to_string()),
                (2, 15, "let x = a[i]".to_string()),
            ]
        );
    }
}
