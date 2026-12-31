//! Zero-dependency interactive SVG flamegraph generator for `flint profile`.
//!
//! Produces a self-contained, valid-XML interactive SVG with:
//! - Merged alphabetical call-stack trie (root `all` at bottom, callees above callers)
//! - Leaf hot-line breakdown frames when PC-to-source-line mappings are available
//! - Warm flame palette for Flint user functions, bright gold for hot lines, cool blue/slate for runtime/OS
//! - Rich `<title>` tooltips + live footer hover bar (samples, inclusive/self %, hot lines, frame/spills/bounds)
//! - Interactive click-to-zoom with ancestor dimming + Reset Zoom button
//! - Interactive Search (`Search` button + `Ctrl+F` / `/`) with magenta highlight & non-overlapping `Matched: X.X%`

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Compiler and profiling metadata attached to a Flint function symbol.
#[derive(Debug, Clone, Default)]
pub(crate) struct FnMeta {
    pub is_flint_fn: bool,
    pub frame_bytes: Option<u32>,
    pub code_bytes: Option<usize>,
    pub spilled_slots: usize,
    pub spilled_vals: usize,
    pub static_bounds: usize,
    pub runtime_bounds: usize,
    /// Top hot source lines for this function: `(line_number, sample_count, source_snippet)`.
    pub hot_lines: Vec<(usize, usize, String)>,
}

/// A single sampled call stack with optional per-stack leaf hot-line breakdown.
#[derive(Debug, Clone)]
pub(crate) struct StackSample {
    /// Call stack ordered root-to-leaf (e.g. `["start", "main", "dot_f32xN"]`).
    pub frames: Vec<String>,
    /// Total samples observed at this exact call stack leaf.
    pub count: usize,
    /// Optional breakdown of leaf samples by source line: `(line_no, count, trimmed_snippet)`.
    /// The sum of counts here must be `<= self.count`.
    pub hot_lines: Vec<(usize, usize, String)>,
}

/// Configuration for rendering an SVG flamegraph.
#[derive(Debug, Clone)]
pub(crate) struct FlamegraphConfig {
    pub title: String,
    pub subtitle: String,
    pub width: f64,
    pub row_height: f64,
    pub font_size: f64,
}

impl Default for FlamegraphConfig {
    fn default() -> Self {
        Self {
            title: "Flint Flamegraph".to_string(),
            subtitle: String::new(),
            width: 1280.0,
            row_height: 20.0,
            font_size: 12.0,
        }
    }
}

/// Classification of a flamegraph frame for color-coding and metadata display.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrameKind {
    Root,
    Flint,
    HotLine(usize),
    Runtime,
}

impl FrameKind {
    fn as_str(self) -> &'static str {
        match self {
            FrameKind::Root => "root",
            FrameKind::Flint => "flint",
            FrameKind::HotLine(_) => "line",
            FrameKind::Runtime => "runtime",
        }
    }
}

/// Deterministic ordering key for trie children at each level:
/// regular function frames sort alphabetically so adjacent identical frames merge cleanly,
/// while leaf hot-line breakdown frames sort by source line number.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct TrieKey {
    is_hot_line: bool,
    line_no: usize,
    name: String,
}

/// Node in the merged call-stack trie.
#[derive(Debug, Clone)]
pub(crate) struct TrieNode {
    pub name: String,
    pub kind: FrameKind,
    pub inclusive: usize,
    pub direct_self: usize,
    pub hot_line_self: usize,
    children: BTreeMap<TrieKey, TrieNode>,
}

impl TrieNode {
    fn new(name: String, kind: FrameKind) -> Self {
        Self {
            name,
            kind,
            inclusive: 0,
            direct_self: 0,
            hot_line_self: 0,
            children: BTreeMap::new(),
        }
    }

    pub(crate) fn self_samples(&self) -> usize {
        match self.kind {
            FrameKind::HotLine(_) => self.inclusive,
            _ => self.direct_self + self.hot_line_self,
        }
    }

    fn max_depth(&self) -> usize {
        let mut best = 0usize;
        for child in self.children.values() {
            best = best.max(1 + child.max_depth());
        }
        best
    }
}

/// A laid-out rectangle in SVG coordinates (useful for both rendering and geometry verification tests).
#[derive(Debug, Clone)]
pub(crate) struct LayoutFrame {
    pub name: String,
    pub kind: FrameKind,
    pub depth: usize,
    pub x0: usize,
    pub width_samples: usize,
    pub self_samples: usize,
    pub px: f64,
    pub py: f64,
    pub pw: f64,
    pub ph: f64,
    pub fill: String,
    pub text_fill: String,
    pub tooltip: String,
    pub status_line: String,
}

/// Escape text or attribute values for strict XML safety.
pub(crate) fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            // Strip XML 1.0 illegal control characters while keeping tab/newline
            c if c.is_control() && c != '\t' && c != '\n' && c != '\r' => {}
            c => out.push(c),
        }
    }
    out
}

/// Format a leaf hot-line frame label such as `L35: acc0 = acc0.fma(a0, b0)`.
pub(crate) fn format_hot_line_label(line_no: usize, snippet: &str) -> String {
    let trimmed = snippet.trim();
    if trimmed.is_empty() {
        format!("L{line_no}")
    } else {
        let mut compact = String::new();
        let mut prev_ws = false;
        let mut truncated = false;
        for ch in trimmed.chars() {
            if ch.is_whitespace() {
                if !prev_ws {
                    compact.push(' ');
                    prev_ws = true;
                }
            } else {
                compact.push(ch);
                prev_ws = false;
            }
            if compact.chars().count() >= 56 {
                truncated = true;
                break;
            }
        }
        let body = compact.trim_end();
        if truncated {
            format!("L{line_no}: {body}\u{2026}")
        } else {
            format!("L{line_no}: {body}")
        }
    }
}

fn classify_symbol(name: &str, fn_meta: &BTreeMap<String, FnMeta>) -> FrameKind {
    if let Some(m) = fn_meta.get(name) {
        if m.is_flint_fn {
            return FrameKind::Flint;
        }
        return FrameKind::Runtime;
    }
    if !fn_meta.is_empty() {
        // When compiler metadata is present, we know the exact set of Flint functions.
        return FrameKind::Runtime;
    }
    // Heuristic fallback when invoked without compiler metadata.
    let lower = name.to_ascii_lowercase();
    if lower == "start"
        || lower.starts_with("dyld")
        || lower.starts_with("_dyld")
        || lower.starts_with("libsystem")
        || lower.starts_with("libdyld")
        || lower.starts_with("pthread")
        || lower.starts_with("mach_")
        || lower.starts_with("_platform_")
        || lower.starts_with("__")
        || matches!(
            lower.as_str(),
            "malloc" | "free" | "realloc" | "calloc" | "mmap" | "munmap" | "write" | "read"
                | "open" | "close" | "syscall" | "memcpy" | "memmove" | "memset"
        )
    {
        FrameKind::Runtime
    } else {
        FrameKind::Flint
    }
}

/// Build a merged call-stack trie from sampled stacks.
///
/// - Root node is `"all"` at depth 0.
/// - Identical prefixes merge cleanly across stacks.
/// - Children at each level are sorted alphabetically (hot-line children sorted by line number).
pub(crate) fn build_call_tree(
    samples: &[StackSample],
    fn_meta: &BTreeMap<String, FnMeta>,
) -> TrieNode {
    let mut root = TrieNode::new("all".to_string(), FrameKind::Root);
    for sample in samples {
        if sample.count == 0 {
            continue;
        }
        root.inclusive += sample.count;
        let mut cur = &mut root;
        for frame in &sample.frames {
            if frame.is_empty() {
                continue;
            }
            let kind = classify_symbol(frame, fn_meta);
            let key = TrieKey {
                is_hot_line: false,
                line_no: 0,
                name: frame.clone(),
            };
            cur = cur
                .children
                .entry(key)
                .or_insert_with(|| TrieNode::new(frame.clone(), kind));
            cur.inclusive += sample.count;
        }

        let mut line_total = 0usize;
        if !sample.hot_lines.is_empty() {
            for &(ln, lcnt, ref snippet) in &sample.hot_lines {
                if lcnt == 0 || ln == 0 {
                    continue;
                }
                let remaining = sample.count.saturating_sub(line_total);
                let take = lcnt.min(remaining);
                if take == 0 {
                    break;
                }
                line_total += take;
                let label = format_hot_line_label(ln, snippet);
                let key = TrieKey {
                    is_hot_line: true,
                    line_no: ln,
                    name: label.clone(),
                };
                let child = cur
                    .children
                    .entry(key)
                    .or_insert_with(|| TrieNode::new(label, FrameKind::HotLine(ln)));
                child.inclusive += take;
                child.direct_self += take;
            }
        }
        cur.hot_line_self += line_total;
        cur.direct_self += sample.count.saturating_sub(line_total);
    }
    root
}

/// Deterministic FNV-1a 64-bit hash for stable per-symbol colors.
fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn frame_colors(name: &str, kind: FrameKind) -> (String, String) {
    match kind {
        FrameKind::Root => ("#2b3445".to_string(), "#e2e8f0".to_string()),
        FrameKind::Flint => {
            let h = fnv1a_64(name);
            let h1 = ((h & 0xffff) as f64) / 65535.0;
            let h2 = (((h >> 16) & 0xffff) as f64) / 65535.0;
            let h3 = (((h >> 32) & 0xffff) as f64) / 65535.0;
            // Warm flame spectrum: ember coral-red -> orange -> amber -> gold
            let r = (224.0 + 28.0 * h1).round() as u8;
            let g = (108.0 + 80.0 * h2).round() as u8;
            let b = (48.0 + 38.0 * h3).round() as u8;
            (format!("#{r:02x}{g:02x}{b:02x}"), "#11131a".to_string())
        }
        FrameKind::HotLine(ln) => {
            let h = fnv1a_64(&format!("L{ln}:{name}"));
            let t = ((h & 0xffff) as f64) / 65535.0;
            // Bright warm gold highlight for hot source lines
            let r = (242.0 + 12.0 * t).round() as u8;
            let g = (196.0 + 26.0 * (1.0 - t)).round() as u8;
            let b = (94.0 + 32.0 * t).round() as u8;
            (format!("#{r:02x}{g:02x}{b:02x}"), "#1a1408".to_string())
        }
        FrameKind::Runtime => {
            let h = fnv1a_64(name);
            let h1 = ((h & 0xffff) as f64) / 65535.0;
            let h2 = (((h >> 16) & 0xffff) as f64) / 65535.0;
            // Cool steel-blue / slate palette for libc / kernel / runtime frames
            let r = (114.0 + 42.0 * h1).round() as u8;
            let g = (160.0 + 38.0 * h2).round() as u8;
            let b = (200.0 + 36.0 * h1).round() as u8;
            (format!("#{r:02x}{g:02x}{b:02x}"), "#0f172a".to_string())
        }
    }
}

fn truncate_label(label: &str, pw: f64, font_size: f64) -> String {
    if pw < 24.0 {
        return String::new();
    }
    let char_w = font_size * 0.59;
    let max_chars = ((pw - 8.0) / char_w).floor() as usize;
    if max_chars < 2 {
        return String::new();
    }
    let count = label.chars().count();
    if count <= max_chars {
        label.to_string()
    } else if max_chars >= 3 {
        let mut s: String = label.chars().take(max_chars - 1).collect();
        s.push('\u{2026}');
        s
    } else {
        String::new()
    }
}

fn build_frame_info(
    node: &TrieNode,
    total_samples: usize,
    fn_meta: &BTreeMap<String, FnMeta>,
) -> (String, String) {
    let total_f = total_samples.max(1) as f64;
    let incl_pct = (node.inclusive as f64) * 100.0 / total_f;
    let self_cnt = node.self_samples();
    let self_pct = (self_cnt as f64) * 100.0 / total_f;

    let mut status = if matches!(node.kind, FrameKind::HotLine(_)) {
        format!(
            "{} ({} samples, {:.1}% total)",
            node.name, node.inclusive, incl_pct
        )
    } else {
        format!(
            "{} ({} samples, {:.1}% incl, {:.1}% self)",
            node.name, node.inclusive, incl_pct, self_pct
        )
    };

    let mut tooltip = String::new();
    let _ = writeln!(tooltip, "{}", node.name);
    if matches!(node.kind, FrameKind::HotLine(_)) {
        let _ = write!(
            tooltip,
            "Samples: {} ({:.2}% of total)",
            node.inclusive, incl_pct
        );
    } else {
        let _ = write!(
            tooltip,
            "Samples: {} ({:.2}% inclusive, {} / {:.2}% self)",
            node.inclusive, incl_pct, self_cnt, self_pct
        );
    }

    if node.kind == FrameKind::Flint {
        if let Some(meta) = fn_meta.get(&node.name) {
            let mut details = Vec::new();
            if let Some(fb) = meta.frame_bytes {
                details.push(format!("frame {fb} B"));
            }
            let total_spills = meta.spilled_slots + meta.spilled_vals;
            details.push(format!(
                "spills {} ({}s+{}v)",
                total_spills, meta.spilled_slots, meta.spilled_vals
            ));
            if meta.static_bounds > 0 || meta.runtime_bounds > 0 {
                details.push(format!(
                    "bounds {} static / {} rt",
                    meta.static_bounds, meta.runtime_bounds
                ));
            }
            if !details.is_empty() {
                let joined = details.join(", ");
                let _ = write!(status, " | {joined}");
                let _ = write!(tooltip, "\nCompiler: {joined}");
                if let Some(cb) = meta.code_bytes {
                    let _ = write!(tooltip, ", {cb} B code");
                }
            }
            if !meta.hot_lines.is_empty() {
                let top_status: Vec<String> = meta
                    .hot_lines
                    .iter()
                    .take(3)
                    .map(|(ln, c, _)| {
                        let p = (*c as f64) * 100.0 / total_f;
                        format!("L{ln} ({p:.1}%)")
                    })
                    .collect();
                let _ = write!(status, " | hot: {}", top_status.join(", "));

                let _ = write!(tooltip, "\nHot lines:");
                for (ln, c, snip) in meta.hot_lines.iter().take(4) {
                    let p = (*c as f64) * 100.0 / total_f;
                    let trimmed = snip.trim();
                    if trimmed.is_empty() {
                        let _ = write!(tooltip, "\n  L{ln}: {p:.1}% ({c})");
                    } else {
                        let short: String = trimmed.chars().take(48).collect();
                        let _ = write!(tooltip, "\n  L{ln}: {p:.1}% ({c}) | {short}");
                    }
                }
            }
        }
    }

    (tooltip, status)
}

const MARGIN_X: f64 = 16.0;
const HEADER_H: f64 = 62.0;
const PAD_TOP: f64 = 12.0;
const PAD_BOTTOM: f64 = 14.0;
const FOOTER_H: f64 = 38.0;

/// Compute pixel geometry for every node in the call tree.
pub(crate) fn layout_call_tree(
    root: &TrieNode,
    fn_meta: &BTreeMap<String, FnMeta>,
    cfg: &FlamegraphConfig,
) -> (Vec<LayoutFrame>, f64, usize) {
    let total = root.inclusive;
    let max_depth = root.max_depth();
    let levels = max_depth + 1;
    let chart_w = (cfg.width - 2.0 * MARGIN_X).max(100.0);
    let chart_h = (levels as f64) * cfg.row_height;
    let total_h = HEADER_H + PAD_TOP + chart_h + PAD_BOTTOM + FOOTER_H;

    if total == 0 {
        return (Vec::new(), total_h.max(220.0), max_depth);
    }

    let mut out = Vec::new();
    #[allow(clippy::too_many_arguments)]
    fn visit(
        node: &TrieNode,
        depth: usize,
        x0: usize,
        total: usize,
        max_depth: usize,
        chart_w: f64,
        cfg: &FlamegraphConfig,
        fn_meta: &BTreeMap<String, FnMeta>,
        out: &mut Vec<LayoutFrame>,
    ) {
        if node.inclusive == 0 {
            return;
        }
        let px = MARGIN_X + (x0 as f64 / total as f64) * chart_w;
        let pw = (node.inclusive as f64 / total as f64) * chart_w;
        let py = HEADER_H + PAD_TOP + ((max_depth - depth) as f64) * cfg.row_height;
        let ph = (cfg.row_height - 1.0).max(1.0);
        let (fill, text_fill) = frame_colors(&node.name, node.kind);
        let (tooltip, status_line) = build_frame_info(node, total, fn_meta);

        out.push(LayoutFrame {
            name: node.name.clone(),
            kind: node.kind,
            depth,
            x0,
            width_samples: node.inclusive,
            self_samples: node.self_samples(),
            px,
            py,
            pw,
            ph,
            fill,
            text_fill,
            tooltip,
            status_line,
        });

        let mut child_x = x0;
        for child in node.children.values() {
            visit(
                child,
                depth + 1,
                child_x,
                total,
                max_depth,
                chart_w,
                cfg,
                fn_meta,
                out,
            );
            child_x += child.inclusive;
        }
    }

    visit(root, 0, 0, total, max_depth, chart_w, cfg, fn_meta, &mut out);
    (out, total_h, max_depth)
}

/// Render a complete, self-contained, interactive SVG flamegraph string.
pub(crate) fn render_flamegraph_svg(
    samples: &[StackSample],
    fn_meta: &BTreeMap<String, FnMeta>,
    cfg: &FlamegraphConfig,
) -> (String, usize, usize) {
    let root = build_call_tree(samples, fn_meta);
    let total_samples = root.inclusive;
    let (frames, total_h, _max_depth) = layout_call_tree(&root, fn_meta, cfg);
    let frame_count = frames.len();
    let width = cfg.width.max(320.0);
    let chart_w = (width - 2.0 * MARGIN_X).max(100.0);
    let footer_y = total_h - FOOTER_H;

    let mut svg = String::with_capacity(frames.len() * 320 + 8192);
    let _ = writeln!(svg, r#"<?xml version="1.0" encoding="UTF-8" standalone="no"?>"#);
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="{width:.0}" height="{total_h:.0}" viewBox="0 0 {width:.0} {total_h:.0}" id="flint-flamegraph">"#
    );

    // Embedded styles
    let _ = writeln!(svg, "  <style><![CDATA[");
    let _ = writeln!(
        svg,
        "    svg {{ background: #11131a; font-family: -apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, Helvetica, Arial, sans-serif; user-select: none; }}"
    );
    let _ = writeln!(svg, "    .hdr-bg {{ fill: #171b26; }}");
    let _ = writeln!(svg, "    .ftr-bg {{ fill: #171b26; }}");
    let _ = writeln!(svg, "    .divider {{ stroke: #272f42; stroke-width: 1; }}");
    let _ = writeln!(svg, "    .title {{ fill: #f8fafc; font-size: 16px; font-weight: 700; }}");
    let _ = writeln!(svg, "    .subtitle {{ fill: #94a3b8; font-size: 11.5px; }}");
    let _ = writeln!(svg, "    .legend-lbl {{ fill: #cbd5e1; font-size: 11px; }}");
    let _ = writeln!(svg, "    .status-txt {{ fill: #e2e8f0; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}");
    let _ = writeln!(svg, "    .matched-txt {{ fill: #f0abfc; font-size: 12px; font-weight: 700; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}");
    let _ = writeln!(svg, "    .hint-txt {{ fill: #64748b; font-size: 11px; }}");
    let _ = writeln!(svg, "    .btn {{ cursor: pointer; }}");
    let _ = writeln!(svg, "    .btn rect {{ fill: #232a3b; stroke: #3b465e; stroke-width: 1; rx: 5; transition: fill 0.12s; }}");
    let _ = writeln!(svg, "    .btn:hover rect {{ fill: #2f3950; stroke: #64748b; }}");
    let _ = writeln!(svg, "    .btn.active rect {{ fill: #3b264d; stroke: #c084fc; }}");
    let _ = writeln!(svg, "    .btn text {{ fill: #e2e8f0; font-size: 12px; font-weight: 600; text-anchor: middle; }}");
    let _ = writeln!(svg, "    .frame {{ cursor: pointer; transition: opacity 0.12s; }}");
    let _ = writeln!(svg, "    .frame rect {{ stroke: #11131a; stroke-width: 0.75; }}");
    let _ = writeln!(svg, "    .frame:hover rect {{ stroke: #ffffff; stroke-width: 1.25; }}");
    let _ = writeln!(svg, "    .frame text {{ font-size: {:.1}px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; pointer-events: none; }}", cfg.font_size);
    let _ = writeln!(svg, "    .frame.dimmed {{ opacity: 0.44; }}");
    let _ = writeln!(svg, "    .frame.matched rect {{ fill: #d946ef !important; stroke: #fae8ff !important; stroke-width: 1.1; }}");
    let _ = writeln!(svg, "    .frame.matched text {{ fill: #ffffff !important; font-weight: 700; }}");
    let _ = writeln!(svg, "  ]]></style>");

    // Header bar
    let _ = writeln!(svg, r#"  <rect class="hdr-bg" x="0" y="0" width="{width:.0}" height="{HEADER_H:.0}" />"#);
    let _ = writeln!(svg, r#"  <line class="divider" x1="0" y1="{HEADER_H:.0}" x2="{width:.0}" y2="{HEADER_H:.0}" />"#);
    let _ = writeln!(
        svg,
        r#"  <text class="title" x="{MARGIN_X:.0}" y="25">{}</text>"#,
        xml_escape(&cfg.title)
    );
    if !cfg.subtitle.is_empty() {
        let _ = writeln!(
            svg,
            r#"  <text class="subtitle" x="{MARGIN_X:.0}" y="45">{}</text>"#,
            xml_escape(&cfg.subtitle)
        );
    }

    // Legend + interactive buttons on the right side of the header
    let btn_search_w = 112.0;
    let btn_reset_w = 98.0;
    let btn_h = 28.0;
    let btn_y = 17.0;
    let btn_search_x = width - MARGIN_X - btn_search_w;
    let btn_reset_x = btn_search_x - 10.0 - btn_reset_w;

    // Color legend to the left of buttons
    let legend_x = btn_reset_x - 260.0;
    if legend_x > 360.0 {
        let _ = writeln!(svg, r#"  <g id="legend">"#);
        let _ = writeln!(
            svg,
            r##"    <rect x="{:.0}" y="25" width="11" height="11" rx="2" fill="#ea7a3c" />"##,
            legend_x
        );
        let _ = writeln!(
            svg,
            r#"    <text class="legend-lbl" x="{:.0}" y="34">Flint fn</text>"#,
            legend_x + 16.0
        );
        let _ = writeln!(
            svg,
            r##"    <rect x="{:.0}" y="25" width="11" height="11" rx="2" fill="#f6cf6b" />"##,
            legend_x + 74.0
        );
        let _ = writeln!(
            svg,
            r#"    <text class="legend-lbl" x="{:.0}" y="34">Hot line</text>"#,
            legend_x + 90.0
        );
        let _ = writeln!(
            svg,
            r##"    <rect x="{:.0}" y="25" width="11" height="11" rx="2" fill="#82b2d8" />"##,
            legend_x + 152.0
        );
        let _ = writeln!(
            svg,
            r#"    <text class="legend-lbl" x="{:.0}" y="34">Runtime / OS</text>"#,
            legend_x + 168.0
        );
        let _ = writeln!(svg, r#"  </g>"#);
    }

    // Reset Zoom button
    let _ = writeln!(
        svg,
        r#"  <g id="btn-reset" class="btn" role="button" tabindex="0">"#
    );
    let _ = writeln!(
        svg,
        r#"    <title>Reset horizontal zoom to 100% (Esc)</title>"#
    );
    let _ = writeln!(
        svg,
        r#"    <rect x="{btn_reset_x:.0}" y="{btn_y:.0}" width="{btn_reset_w:.0}" height="{btn_h:.0}" />"#
    );
    let _ = writeln!(
        svg,
        r#"    <text x="{:.1}" y="{:.1}">Reset Zoom</text>"#,
        btn_reset_x + btn_reset_w / 2.0,
        btn_y + 18.0
    );
    let _ = writeln!(svg, r#"  </g>"#);

    // Search button
    let _ = writeln!(
        svg,
        r#"  <g id="btn-search" class="btn" role="button" tabindex="0">"#
    );
    let _ = writeln!(
        svg,
        r#"    <title>Highlight matching frames (Ctrl+F or /)</title>"#
    );
    let _ = writeln!(
        svg,
        r#"    <rect x="{btn_search_x:.0}" y="{btn_y:.0}" width="{btn_search_w:.0}" height="{btn_h:.0}" />"#
    );
    let _ = writeln!(
        svg,
        r#"    <text id="btn-search-label" x="{:.1}" y="{:.1}">Search</text>"#,
        btn_search_x + btn_search_w / 2.0,
        btn_y + 18.0
    );
    let _ = writeln!(svg, r#"  </g>"#);

    // Frames layer
    let _ = writeln!(svg, r#"  <g id="frames-layer">"#);
    if frames.is_empty() {
        let mid_y = HEADER_H + (footer_y - HEADER_H) * 0.5;
        let _ = writeln!(
            svg,
            r#"    <text class="subtitle" x="{:.1}" y="{:.1}" text-anchor="middle">No samples captured — increase workload or pass --duration</text>"#,
            width * 0.5,
            mid_y
        );
    } else {
        for f in &frames {
            let label = truncate_label(&f.name, f.pw, cfg.font_size);
            let ty = f.py + f.ph * 0.5 + cfg.font_size * 0.34;
            let _ = writeln!(
                svg,
                r#"    <g class="frame" data-name="{}" data-x="{}" data-w="{}" data-d="{}" data-self="{}" data-kind="{}" data-info="{}">"#,
                xml_escape(&f.name),
                f.x0,
                f.width_samples,
                f.depth,
                f.self_samples,
                f.kind.as_str(),
                xml_escape(&f.status_line)
            );
            let _ = writeln!(svg, r#"      <title>{}</title>"#, xml_escape(&f.tooltip));
            let _ = writeln!(
                svg,
                r#"      <rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}" rx="2" fill="{}" />"#,
                f.px,
                f.py,
                f.pw.max(0.5),
                f.ph,
                f.fill
            );
            let _ = writeln!(
                svg,
                r#"      <text x="{:.2}" y="{:.2}" fill="{}">{}</text>"#,
                f.px + 4.0,
                ty,
                f.text_fill,
                xml_escape(&label)
            );
            let _ = writeln!(svg, r#"    </g>"#);
        }
    }
    let _ = writeln!(svg, r#"  </g>"#);

    // Footer status bar
    let _ = writeln!(
        svg,
        r#"  <rect class="ftr-bg" x="0" y="{footer_y:.0}" width="{width:.0}" height="{FOOTER_H:.0}" />"#
    );
    let _ = writeln!(
        svg,
        r#"  <line class="divider" x1="0" y1="{footer_y:.0}" x2="{width:.0}" y2="{footer_y:.0}" />"#
    );
    let status_y = footer_y + 23.0;
    let _ = writeln!(
        svg,
        r#"  <text id="status-text" class="status-txt" x="{MARGIN_X:.0}" y="{status_y:.1}">Hover a frame for details • Click any frame to zoom • Ctrl+F to search</text>"#
    );
    let _ = writeln!(
        svg,
        r#"  <text id="matched-text" class="matched-txt" x="{:.0}" y="{status_y:.1}" text-anchor="end"></text>"#,
        width - MARGIN_X
    );

    // Interactive JS for hover status bar, horizontal click-to-zoom, ancestor dimming, Reset Zoom, and Search + Matched %
    let _ = writeln!(svg, "  <script type=\"application/ecmascript\"><![CDATA[");
    let _ = writeln!(
        svg,
        r#"  (function() {{
    var TOTAL = {total_samples};
    var CHART_X = {MARGIN_X:.2};
    var CHART_W = {chart_w:.2};
    var CHAR_W = {:.2};
    var DEFAULT_STATUS = "Hover a frame for details \u2022 Click any frame to zoom \u2022 Ctrl+F to search";

    var framesLayer = document.getElementById("frames-layer");
    var statusEl = document.getElementById("status-text");
    var matchedEl = document.getElementById("matched-text");
    var btnReset = document.getElementById("btn-reset");
    var btnSearch = document.getElementById("btn-search");
    var btnSearchLabel = document.getElementById("btn-search-label");

    var nodes = framesLayer ? framesLayer.querySelectorAll("g.frame") : [];
    var frames = [];
    for (var i = 0; i < nodes.length; i++) {{
      var g = nodes[i];
      frames.push({{
        g: g,
        rect: g.querySelector("rect"),
        text: g.querySelector("text"),
        name: g.getAttribute("data-name") || "",
        x: parseInt(g.getAttribute("data-x") || "0", 10),
        w: parseInt(g.getAttribute("data-w") || "0", 10),
        d: parseInt(g.getAttribute("data-d") || "0", 10),
        info: g.getAttribute("data-info") || ""
      }});
    }}

    var zoomX = 0;
    var zoomW = TOTAL > 0 ? TOTAL : 1;
    var zoomDepth = 0;
    var zoomName = "all";
    var searchQuery = "";

    function truncateLabel(name, pw) {{
      if (pw < 24) return "";
      var maxChars = Math.floor((pw - 8) / CHAR_W);
      if (maxChars < 2) return "";
      if (name.length <= maxChars) return name;
      if (maxChars >= 3) return name.slice(0, maxChars - 1) + "\u2026";
      return "";
    }}

    function defaultStatusText() {{
      if (zoomDepth === 0 && zoomX === 0 && zoomW === TOTAL) {{
        return DEFAULT_STATUS;
      }}
      var pct = TOTAL > 0 ? (zoomW * 100.0 / TOTAL).toFixed(1) : "0.0";
      return "Zoomed: " + zoomName + " (" + zoomW + " samples, " + pct + "% of total) \u2022 Click Reset Zoom or press Esc";
    }}

    function recomputeMatched() {{
      if (!searchQuery) {{
        matchedEl.textContent = "";
        return;
      }}
      var intervals = [];
      var zx1 = zoomX + zoomW;
      for (var i = 0; i < frames.length; i++) {{
        var f = frames[i];
        if (!f.g.classList.contains("matched")) continue;
        var s = Math.max(f.x, zoomX);
        var e = Math.min(f.x + f.w, zx1);
        if (e > s) intervals.push([s, e]);
      }}
      intervals.sort(function(a, b) {{ return a[0] - b[0]; }});
      var covered = 0;
      var curS = -1;
      var curE = -1;
      for (var j = 0; j < intervals.length; j++) {{
        var s2 = intervals[j][0];
        var e2 = intervals[j][1];
        if (curS < 0) {{
          curS = s2; curE = e2;
        }} else if (s2 <= curE) {{
          if (e2 > curE) curE = e2;
        }} else {{
          covered += (curE - curS);
          curS = s2; curE = e2;
        }}
      }}
      if (curS >= 0) covered += (curE - curS);
      var pct = zoomW > 0 ? (covered * 100.0 / zoomW) : 0.0;
      matchedEl.textContent = "Matched: " + pct.toFixed(1) + "%";
    }}

    function applyZoom(zx, zw, zd, zname) {{
      if (zw <= 0) return;
      zoomX = zx;
      zoomW = zw;
      zoomDepth = zd;
      zoomName = zname || "all";
      var zx1 = zoomX + zoomW;
      for (var i = 0; i < frames.length; i++) {{
        var f = frames[i];
        var fx0 = f.x;
        var fx1 = f.x + f.w;
        if (fx1 <= zoomX || fx0 >= zx1) {{
          f.g.style.display = "none";
          continue;
        }}
        f.g.style.display = "";
        var vx0 = Math.max(fx0, zoomX);
        var vx1 = Math.min(fx1, zx1);
        var px = CHART_X + ((vx0 - zoomX) / zoomW) * CHART_W;
        var pw = Math.max(0.5, ((vx1 - vx0) / zoomW) * CHART_W);
        f.rect.setAttribute("x", px.toFixed(2));
        f.rect.setAttribute("width", pw.toFixed(2));
        f.text.setAttribute("x", (px + 4).toFixed(2));
        f.text.textContent = truncateLabel(f.name, pw);
        if (f.d < zoomDepth) {{
          f.g.classList.add("dimmed");
        }} else {{
          f.g.classList.remove("dimmed");
        }}
      }}
      var isZoomed = (zoomDepth > 0 || zoomX > 0 || zoomW < TOTAL);
      if (btnReset) {{
        if (isZoomed) btnReset.classList.add("active");
        else btnReset.classList.remove("active");
      }}
      statusEl.textContent = defaultStatusText();
      recomputeMatched();
    }}

    function resetZoom() {{
      if (TOTAL > 0) applyZoom(0, TOTAL, 0, "all");
    }}

    function applySearch(raw) {{
      var q = (raw || "").trim();
      searchQuery = q;
      if (!q) {{
        for (var i = 0; i < frames.length; i++) {{
          frames[i].g.classList.remove("matched");
        }}
        if (btnSearch) btnSearch.classList.remove("active");
        if (btnSearchLabel) btnSearchLabel.textContent = "Search";
        matchedEl.textContent = "";
        return;
      }}
      var re = null;
      try {{
        re = new RegExp(q, "i");
      }} catch (_err) {{
        re = null;
      }}
      var qLow = q.toLowerCase();
      for (var j = 0; j < frames.length; j++) {{
        var f = frames[j];
        var hit = re ? re.test(f.name) : (f.name.toLowerCase().indexOf(qLow) !== -1);
        if (hit) f.g.classList.add("matched");
        else f.g.classList.remove("matched");
      }}
      if (btnSearch) btnSearch.classList.add("active");
      if (btnSearchLabel) {{
        var shortQ = q.length > 9 ? (q.slice(0, 8) + "\u2026") : q;
        btnSearchLabel.textContent = "Clear: " + shortQ;
      }}
      recomputeMatched();
    }}

    function promptSearch() {{
      var q = window.prompt("Search frames (regex or substring; leave blank to clear):", searchQuery);
      if (q !== null) applySearch(q);
    }}

    for (var k = 0; k < frames.length; k++) {{
      (function(f) {{
        f.g.addEventListener("mouseenter", function() {{
          var extra = "";
          if (zoomDepth > 0 && zoomW > 0 && f.w <= zoomW) {{
            extra = " | " + ((f.w * 100.0) / zoomW).toFixed(1) + "% of zoom";
          }}
          statusEl.textContent = f.info + extra;
        }});
        f.g.addEventListener("click", function() {{
          applyZoom(f.x, f.w, f.d, f.name);
        }});
      }})(frames[k]);
    }}

    if (framesLayer) {{
      framesLayer.addEventListener("mouseleave", function() {{
        statusEl.textContent = defaultStatusText();
      }});
    }}
    if (btnReset) {{
      btnReset.addEventListener("click", resetZoom);
    }}
    if (btnSearch) {{
      btnSearch.addEventListener("click", function() {{
        if (searchQuery) applySearch("");
        else promptSearch();
      }});
    }}
    window.addEventListener("keydown", function(e) {{
      if ((e.ctrlKey || e.metaKey) && e.key && e.key.toLowerCase() === "f") {{
        e.preventDefault();
        promptSearch();
      }} else if (e.key === "/") {{
        e.preventDefault();
        promptSearch();
      }} else if (e.key === "Escape") {{
        if (searchQuery) applySearch("");
        else resetZoom();
      }}
    }});
  }})();"#,
        cfg.font_size * 0.59
    );
    let _ = writeln!(svg, "  ]]></script>");
    let _ = writeln!(svg, "</svg>");

    (svg, total_samples, frame_count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xml_escape_handles_all_special_chars() {
        let raw = r#"foo<bar> & "baz" 'qux'"#;
        let escaped = xml_escape(raw);
        assert_eq!(escaped, "foo&lt;bar&gt; &amp; &quot;baz&quot; &#39;qux&#39;");
        assert!(!escaped.contains('<'));
        assert!(!escaped.contains('>'));
    }

    #[test]
    fn call_tree_merges_and_sorts_alphabetically_with_hot_lines() {
        let mut meta = BTreeMap::new();
        meta.insert(
            "main".to_string(),
            FnMeta {
                is_flint_fn: true,
                frame_bytes: Some(32),
                ..FnMeta::default()
            },
        );
        meta.insert(
            "zeta".to_string(),
            FnMeta {
                is_flint_fn: true,
                frame_bytes: Some(0),
                ..FnMeta::default()
            },
        );
        meta.insert(
            "alpha".to_string(),
            FnMeta {
                is_flint_fn: true,
                frame_bytes: Some(16),
                spilled_slots: 1,
                spilled_vals: 2,
                static_bounds: 4,
                runtime_bounds: 1,
                hot_lines: vec![(42, 30, "acc = acc + x[i]".to_string())],
                code_bytes: Some(128),
            },
        );

        let samples = vec![
            StackSample {
                frames: vec!["start".into(), "main".into(), "zeta".into()],
                count: 20,
                hot_lines: vec![],
            },
            StackSample {
                frames: vec!["start".into(), "main".into(), "alpha".into()],
                count: 35,
                hot_lines: vec![
                    (42, 20, "acc = acc + x[i]".into()),
                    (44, 10, "i = i + 1".into()),
                ],
            },
            StackSample {
                frames: vec!["start".into(), "main".into(), "alpha".into()],
                count: 15,
                hot_lines: vec![(42, 10, "acc = acc + x[i]".into())],
            },
        ];

        let tree = build_call_tree(&samples, &meta);
        assert_eq!(tree.name, "all");
        assert_eq!(tree.inclusive, 70);

        let start = tree.children.values().next().unwrap();
        assert_eq!(start.name, "start");
        assert_eq!(start.kind, FrameKind::Runtime);
        assert_eq!(start.inclusive, 70);

        let main = start.children.values().next().unwrap();
        assert_eq!(main.name, "main");
        assert_eq!(main.kind, FrameKind::Flint);
        assert_eq!(main.inclusive, 70);

        // Alphabetical order: alpha before zeta
        let children: Vec<&TrieNode> = main.children.values().collect();
        assert_eq!(children.len(), 2);
        assert_eq!(children[0].name, "alpha");
        assert_eq!(children[0].inclusive, 50); // 35 + 15 merged
        assert_eq!(children[0].self_samples(), 50); // 40 hot lines + 10 direct self
        assert_eq!(children[1].name, "zeta");
        assert_eq!(children[1].inclusive, 20);

        // Hot-line children of alpha merged & sorted by line number
        let hl: Vec<&TrieNode> = children[0].children.values().collect();
        assert_eq!(hl.len(), 2);
        assert_eq!(hl[0].kind, FrameKind::HotLine(42));
        assert_eq!(hl[0].inclusive, 30); // 20 + 10 merged
        assert_eq!(hl[1].kind, FrameKind::HotLine(44));
        assert_eq!(hl[1].inclusive, 10);
    }

    #[test]
    fn svg_geometry_is_valid_non_overlapping_and_interactive() {
        let mut meta = BTreeMap::new();
        for name in ["main", "compute", "helper"] {
            meta.insert(
                name.to_string(),
                FnMeta {
                    is_flint_fn: true,
                    frame_bytes: Some(16),
                    spilled_slots: 1,
                    spilled_vals: 0,
                    static_bounds: 3,
                    runtime_bounds: 1,
                    hot_lines: vec![(10, 25, "x[i] < y[i] && a & b".to_string())],
                    code_bytes: Some(64),
                },
            );
        }
        let samples = vec![
            StackSample {
                frames: vec!["start".into(), "main".into(), "compute".into()],
                count: 60,
                hot_lines: vec![(10, 40, "x[i] < y[i] && a & b".into())],
            },
            StackSample {
                frames: vec!["start".into(), "main".into(), "helper".into()],
                count: 40,
                hot_lines: vec![],
            },
        ];
        let cfg = FlamegraphConfig {
            title: "Flint Flamegraph — test<1>&2.fl".to_string(),
            subtitle: "100 samples, 12.34 ms".to_string(),
            ..FlamegraphConfig::default()
        };

        let tree = build_call_tree(&samples, &meta);
        let (layout, total_h, max_depth) = layout_call_tree(&tree, &meta, &cfg);
        assert!(total_h > 0.0);
        assert_eq!(max_depth, 4); // all(0) -> start(1) -> main(2) -> compute(3) -> L10(4)

        // Verify all widths > 0 and no overlapping intervals at any depth
        let mut by_depth: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
        for f in &layout {
            assert!(f.pw > 0.0, "frame {} had non-positive width", f.name);
            assert!(f.ph > 0.0, "frame {} had non-positive height", f.name);
            assert!(f.px.is_finite() && f.py.is_finite() && f.pw.is_finite());
            by_depth.entry(f.depth).or_default().push((f.px, f.px + f.pw));
        }
        for (depth, mut spans) in by_depth {
            spans.sort_by(|a, b| a.0.total_cmp(&b.0));
            for w in spans.windows(2) {
                assert!(
                    w[0].1 <= w[1].0 + 1e-6,
                    "overlap at depth {depth}: {:?} vs {:?}",
                    w[0],
                    w[1]
                );
            }
        }

        // Verify SVG output contains escaped title, interactive zoom + search JS, and tooltips
        let (svg, total_samples, frame_count) = render_flamegraph_svg(&samples, &meta, &cfg);
        assert_eq!(total_samples, 100);
        assert_eq!(frame_count, layout.len());
        assert!(svg.starts_with("<?xml version=\"1.0\""));
        assert!(svg.contains("test&lt;1&gt;&amp;2.fl"));
        assert!(svg.contains("x[i] &lt; y[i] &amp;&amp; a &amp; b"));
        assert!(svg.contains("function applyZoom("));
        assert!(svg.contains("function resetZoom("));
        assert!(svg.contains("function applySearch("));
        assert!(svg.contains("Matched: "));
        assert!(svg.contains("Reset Zoom"));
        assert!(svg.contains("<title>"));
        assert!(svg.contains("bounds 3 static / 1 rt"));
    }

    #[test]
    fn empty_samples_renders_valid_svg() {
        let cfg = FlamegraphConfig::default();
        let (svg, total, count) = render_flamegraph_svg(&[], &BTreeMap::new(), &cfg);
        assert_eq!(total, 0);
        assert_eq!(count, 0);
        assert!(svg.starts_with("<?xml version=\"1.0\""));
        assert!(svg.contains("No samples captured"));
        assert!(!svg.contains("NaN"));
    }
}
