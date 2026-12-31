use crate::{SourceMap, Span};
use std::collections::BTreeMap;
use std::fmt;
use std::io::IsTerminal;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagLevel {
    Error,
    Warning,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabelStyle {
    Primary,
    Secondary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Label {
    pub span: Span,
    pub message: String,
    pub style: LabelStyle,
    /// Optional path when the label refers to a different file than the primary diagnostic.
    pub file: Option<String>,
}

impl Label {
    pub fn primary(span: Span, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
            style: LabelStyle::Primary,
            file: None,
        }
    }

    pub fn secondary(span: Span, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
            style: LabelStyle::Secondary,
            file: None,
        }
    }

    pub fn secondary_in_file(
        file: impl Into<String>,
        span: Span,
        message: impl Into<String>,
    ) -> Self {
        Self {
            span,
            message: message.into(),
            style: LabelStyle::Secondary,
            file: Some(file.into()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Applicability {
    MachineApplicable,
    MaybeIncorrect,
}

impl Applicability {
    pub fn as_str(self) -> &'static str {
        match self {
            Applicability::MachineApplicable => "machine_applicable",
            Applicability::MaybeIncorrect => "maybe_incorrect",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeSuggestion {
    pub span: Span,
    pub replacement: String,
    pub message: String,
    pub applicability: Applicability,
}

pub type Fix = CodeSuggestion;
pub type Diagnostic = Diag;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diag {
    pub code: &'static str,
    pub level: DiagLevel,
    pub span: Span,
    pub message: String,
    pub labels: Vec<Label>,
    pub notes: Box<Vec<String>>,
    pub helps: Box<Vec<String>>,
    pub suggestion: Option<Box<CodeSuggestion>>,
}

impl Diag {
    pub fn error(code: &'static str, span: Span, message: impl Into<String>) -> Self {
        Self {
            code,
            level: DiagLevel::Error,
            span,
            message: message.into(),
            labels: Vec::new(),
            notes: Box::new(Vec::new()),
            helps: Box::new(Vec::new()),
            suggestion: None,
        }
    }

    pub fn warning(code: &'static str, span: Span, message: impl Into<String>) -> Self {
        Self {
            code,
            level: DiagLevel::Warning,
            span,
            message: message.into(),
            labels: Vec::new(),
            notes: Box::new(Vec::new()),
            helps: Box::new(Vec::new()),
            suggestion: None,
        }
    }

    pub fn with_primary_label(mut self, message: impl Into<String>) -> Self {
        if let Some(existing) = self.labels.iter_mut().find(|l| l.style == LabelStyle::Primary) {
            existing.span = self.span;
            existing.message = message.into();
        } else {
            self.labels.insert(0, Label::primary(self.span, message));
        }
        self
    }

    pub fn with_secondary_label(mut self, span: Span, message: impl Into<String>) -> Self {
        self.labels.push(Label::secondary(span, message));
        self
    }

    pub fn with_secondary_label_in_file(
        mut self,
        file: impl Into<String>,
        span: Span,
        message: impl Into<String>,
    ) -> Self {
        self.labels.push(Label::secondary_in_file(file, span, message));
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.helps.push(help.into());
        self
    }

    pub fn with_suggestion(
        mut self,
        message: impl Into<String>,
        span: Span,
        replacement: impl Into<String>,
        applicability: Applicability,
    ) -> Self {
        self.suggestion = Some(Box::new(CodeSuggestion {
            span,
            replacement: replacement.into(),
            message: message.into(),
            applicability,
        }));
        self
    }

    pub fn with_fix(
        mut self,
        message: impl Into<String>,
        span: Span,
        replacement: impl Into<String>,
    ) -> Self {
        self.suggestion = Some(Box::new(CodeSuggestion {
            span,
            replacement: replacement.into(),
            message: message.into(),
            applicability: Applicability::MachineApplicable,
        }));
        self
    }

    /// Render a clean plain-text diagnostic (deterministic for tests & pipes).
    pub fn render(&self, file: &str, src: &str) -> String {
        self.render_pretty(file, src, false)
    }

    /// Render a clean plain-text multi-file diagnostic using a [`SourceMap`].
    pub fn render_with_map(&self, map: &SourceMap) -> String {
        self.render_pretty_with_map(map, false)
    }

    /// Render a multi-span, context-aware human diagnostic with optional ANSI colors.
    pub fn render_pretty(&self, file: &str, src: &str, color: bool) -> String {
        let map = SourceMap::single(file, src);
        self.render_pretty_with_map(&map, color)
    }

    /// Render a multi-file, multi-span, context-aware human diagnostic using a [`SourceMap`].
    pub fn render_pretty_with_map(&self, map: &SourceMap, color: bool) -> String {
        let palette = Palette::new(color);
        let (prim_file, prim_src, prim_local) = map.lookup_span_or_fallback(self.span);
        let (prim_line, prim_col) = prim_local.line_col(prim_src);
        let sev = match self.level {
            DiagLevel::Error => "error",
            DiagLevel::Warning => "warning",
        };
        let sev_color = match self.level {
            DiagLevel::Error => palette.bold_red,
            DiagLevel::Warning => palette.bold_yellow,
        };

        let mut out = String::new();
        out.push_str(&format!(
            "{sev_color}{sev}[{}]{}: {}{}{}\n",
            self.code, palette.reset, palette.bold, self.message, palette.reset
        ));

        // Partition labels into primary-file labels, mapped cross-file groups, and unmapped files.
        let mut primary_labels: Vec<FileLabel> = Vec::new();
        let mut secondary_groups: Vec<FileLabelGroup<'_>> = Vec::new();
        let mut unmapped_labels: Vec<(&str, Span, &str)> = Vec::new();
        let mut has_primary = false;

        for lbl in &self.labels {
            if lbl.style == LabelStyle::Primary {
                has_primary = true;
            }
            match resolve_label_in_map(map, lbl) {
                ResolvedLabel::Mapped(f, s, local_sp) => {
                    if f == prim_file {
                        primary_labels.push((local_sp, lbl.style, lbl.message.clone()));
                    } else if let Some(group) =
                        secondary_groups.iter_mut().find(|g| g.file == f)
                    {
                        group.labels.push((local_sp, lbl.style, lbl.message.clone()));
                    } else {
                        secondary_groups.push(FileLabelGroup {
                            file: f,
                            src: s,
                            labels: vec![(local_sp, lbl.style, lbl.message.clone())],
                        });
                    }
                }
                ResolvedLabel::Unmapped(f) => {
                    unmapped_labels.push((f, lbl.span, lbl.message.as_str()));
                }
            }
        }
        if !has_primary {
            primary_labels.insert(0, (prim_local, LabelStyle::Primary, String::new()));
        }

        // Resolve suggestion in SourceMap (if present).
        let resolved_sugg: Option<(&str, &str, CodeSuggestion)> = self.suggestion.as_ref().map(|sugg| {
            let (sf, ss, local_sp) = map.lookup_span_or_fallback(sugg.span);
            let mut local = (**sugg).clone();
            local.span = local_sp;
            (sf, ss, local)
        });

        // Compute consistent gutter width across primary file, secondary files, and suggestion.
        let mut max_line = prim_line;
        for (sp, _, _) in &primary_labels {
            let (ln, _) = sp.line_col(prim_src);
            max_line = max_line.max(ln);
        }
        for group in &secondary_groups {
            for (sp, _, _) in &group.labels {
                let (ln, _) = sp.line_col(group.src);
                max_line = max_line.max(ln);
            }
        }
        if let Some((_, sugg_src, ref local_sugg)) = resolved_sugg {
            let (sl, _) = local_sugg.span.line_col(sugg_src);
            max_line = max_line.max(sl);
        }

        let gutter_w = digit_width(max_line).max(2);
        let pad = " ".repeat(gutter_w);

        out.push_str(&format!(
            "{pad}{}-->{} {prim_file}:{prim_line}:{prim_col}\n",
            palette.blue, palette.reset
        ));

        render_file_snippet_block(
            &mut out,
            prim_src,
            &primary_labels,
            prim_line,
            true,
            gutter_w,
            &pad,
            sev_color,
            &palette,
        );

        // Render cross-file secondary labels with exact file paths, line:col, and source snippets.
        for group in &secondary_groups {
            let (sec_line, sec_col) = group
                .labels
                .iter()
                .map(|(sp, _, _)| sp.line_col(group.src))
                .min()
                .unwrap_or((1, 1));
            out.push_str(&format!(
                "{pad}{}:::{} {}:{sec_line}:{sec_col}\n",
                palette.blue, palette.reset, group.file
            ));
            render_file_snippet_block(
                &mut out,
                group.src,
                &group.labels,
                sec_line,
                false,
                gutter_w,
                &pad,
                sev_color,
                &palette,
            );
        }

        // Legacy explicit-file labels whose target file is not in `SourceMap`.
        for (other_file, span, msg) in unmapped_labels {
            out.push_str(&format!(
                "{pad}{}:::{} {other_file} ({}..{}): {msg}\n",
                palette.blue, palette.reset, span.start, span.end
            ));
        }

        for note in self.notes.iter() {
            out.push_str(&format!(
                "{pad} {}={} {}note{}: {note}\n",
                palette.blue, palette.reset, palette.bold, palette.reset
            ));
        }

        for help in self.helps.iter() {
            out.push_str(&format!(
                "{pad} {}={} {}help{}: {help}\n",
                palette.blue, palette.reset, palette.bold_green, palette.reset
            ));
        }

        if let Some((sugg_file, sugg_src, local_sugg)) = resolved_sugg {
            let tag = match local_sugg.applicability {
                Applicability::MachineApplicable => "",
                Applicability::MaybeIncorrect => " (may need adjustment)",
            };
            out.push_str(&format!(
                "{pad} {}={} {}fix{}: {}{tag}\n",
                palette.blue, palette.reset, palette.bold_green, palette.reset, local_sugg.message
            ));
            if sugg_file != prim_file {
                let (sl, sc) = local_sugg.span.line_col(sugg_src);
                out.push_str(&format!(
                    "{pad}{}:::{} {sugg_file}:{sl}:{sc}\n",
                    palette.blue, palette.reset
                ));
            }
            render_suggestion_preview(&mut out, sugg_src, &local_sugg, gutter_w, &palette);
        }

        out
    }

    /// Emit a single compact JSON object (JSONL-ready) with full spans, labels, notes, helps, and suggestion.
    pub fn render_json(&self, file: &str, src: &str) -> String {
        let map = SourceMap::single(file, src);
        self.render_json_with_map(&map)
    }

    /// Emit a single compact JSON object (JSONL-ready) resolving all spans through `map`.
    pub fn render_json_with_map(&self, map: &SourceMap) -> String {
        let (prim_file, prim_src, prim_local) = map.lookup_span_or_fallback(self.span);
        let (line, col) = prim_local.line_col(prim_src);
        let (end_line, end_col) = prim_local.end_line_col(prim_src);
        let sev = match self.level {
            DiagLevel::Error => "error",
            DiagLevel::Warning => "warning",
        };

        let mut s = String::with_capacity(256);
        s.push_str(&format!(
            "{{\"code\":\"{}\",\"severity\":\"{}\",\"message\":\"{}\",\"file\":\"{}\",\"line\":{},\"col\":{},\"end_line\":{},\"end_col\":{},\"start_byte\":{},\"end_byte\":{},\"labels\":[",
            json_escape(self.code),
            sev,
            json_escape(&self.message),
            json_escape(prim_file),
            line,
            col,
            end_line,
            end_col,
            prim_local.start,
            prim_local.end,
        ));

        let mut has_primary = false;
        let mut first_lbl = true;
        for lbl in &self.labels {
            if lbl.style == LabelStyle::Primary {
                has_primary = true;
            }
            if !first_lbl {
                s.push(',');
            }
            first_lbl = false;
            append_label_json_with_map(&mut s, lbl, map);
        }
        if !has_primary {
            let synth = Label::primary(self.span, "");
            if !first_lbl {
                s.push(',');
            }
            append_label_json_with_map(&mut s, &synth, map);
        }

        s.push_str("],\"notes\":[");
        for (i, n) in self.notes.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push('"');
            s.push_str(&json_escape(n));
            s.push('"');
        }

        s.push_str("],\"helps\":[");
        for (i, h) in self.helps.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push('"');
            s.push_str(&json_escape(h));
            s.push('"');
        }

        s.push_str("],\"suggestion\":");
        if let Some(sugg) = &self.suggestion {
            let (sf, ss, local_sp) = map.lookup_span_or_fallback(sugg.span);
            let (sl, sc) = local_sp.line_col(ss);
            let (el, ec) = local_sp.end_line_col(ss);
            s.push_str(&format!(
                "{{\"file\":\"{}\",\"message\":\"{}\",\"applicability\":\"{}\",\"start_byte\":{},\"end_byte\":{},\"line\":{},\"col\":{},\"end_line\":{},\"end_col\":{},\"replacement\":\"{}\"}}",
                json_escape(sf),
                json_escape(&sugg.message),
                sugg.applicability.as_str(),
                local_sp.start,
                local_sp.end,
                sl,
                sc,
                el,
                ec,
                json_escape(&sugg.replacement),
            ));
        } else {
            s.push_str("null");
        }
        s.push('}');
        s
    }

    /// Backwards-compatible alias for `render_json`.
    pub fn to_json(&self, file: &str, src: &str) -> String {
        self.render_json(file, src)
    }
}

type FileLabel = (Span, LabelStyle, String);

struct FileLabelGroup<'a> {
    file: &'a str,
    src: &'a str,
    labels: Vec<FileLabel>,
}

enum ResolvedLabel<'a> {
    Mapped(&'a str, &'a str, Span),
    Unmapped(&'a str),
}

fn resolve_label_in_map<'a>(map: &'a SourceMap, lbl: &'a Label) -> ResolvedLabel<'a> {
    if let Some(ref f) = lbl.file {
        if let Some(sf) = map.lookup_by_path(f) {
            let local = if lbl.span.start >= sf.base_offset
                && lbl.span.start <= sf.base_offset + sf.len
            {
                let ls = lbl.span.start - sf.base_offset;
                let le = lbl.span.end.saturating_sub(sf.base_offset).min(sf.len).max(ls);
                Span::new(ls, le)
            } else {
                lbl.span
            };
            return ResolvedLabel::Mapped(&sf.path, &sf.src, local);
        }
        return ResolvedLabel::Unmapped(f.as_str());
    }
    let (f, s, local) = map.lookup_span_or_fallback(lbl.span);
    ResolvedLabel::Mapped(f, s, local)
}

#[allow(clippy::too_many_arguments)]
fn render_file_snippet_block(
    out: &mut String,
    src: &str,
    labels: &[(Span, LabelStyle, String)],
    anchor_line: usize,
    show_context: bool,
    gutter_w: usize,
    pad: &str,
    sev_color: &str,
    palette: &Palette,
) {
    let src_lines: Vec<&str> = split_lines_preserve(src);
    let has_source = !src_lines.is_empty() && anchor_line >= 1 && anchor_line <= src_lines.len();
    if !has_source {
        return;
    }

    let mut by_line: BTreeMap<usize, Vec<(usize, usize, LabelStyle, String)>> = BTreeMap::new();
    for (sp, style, msg) in labels {
        let (s_line, s_col) = sp.line_col(src);
        if s_line == 0 || s_line > src_lines.len() {
            continue;
        }
        let (e_line, e_col) = sp.end_line_col(src);
        let line_len = src_lines[s_line - 1].chars().count();
        let width = if e_line == s_line {
            e_col.saturating_sub(s_col).max(1)
        } else {
            line_len.saturating_sub(s_col.saturating_sub(1)).max(1)
        };
        by_line
            .entry(s_line)
            .or_default()
            .push((s_col, width, *style, msg.clone()));
    }

    if by_line.is_empty() {
        return;
    }

    out.push_str(&format!("{pad} {}|{}\n", palette.blue, palette.reset));

    let labeled_lines: Vec<usize> = by_line.keys().copied().collect();
    let mut lines_to_show: Vec<usize> = Vec::new();

    if labeled_lines.len() == 1 {
        let ln = labeled_lines[0];
        if show_context && ln > 1 && !src_lines[ln - 2].trim().is_empty() {
            lines_to_show.push(ln - 1);
        }
        lines_to_show.push(ln);
    } else {
        for (idx, &ln) in labeled_lines.iter().enumerate() {
            if idx > 0 {
                let prev = labeled_lines[idx - 1];
                if ln == prev + 2 {
                    // Bridge a 1-line gap directly instead of printing `...`.
                    lines_to_show.push(prev + 1);
                }
            }
            lines_to_show.push(ln);
        }
    }

    let mut prev_shown: Option<usize> = None;
    for ln in lines_to_show {
        if let Some(p) = prev_shown {
            if ln > p + 1 {
                out.push_str(&format!("{}...{}\n", palette.blue, palette.reset));
            }
        }
        prev_shown = Some(ln);

        let text = src_lines[ln - 1];
        out.push_str(&format!(
            "{}{ln:>gutter_w$} |{} {text}\n",
            palette.blue, palette.reset
        ));

        if let Some(mut lbls) = by_line.get(&ln).cloned() {
            // Sort labels on same line: primary first, then by column.
            lbls.sort_by_key(|(col, _, style, _)| {
                (if *style == LabelStyle::Primary { 0u8 } else { 1u8 }, *col)
            });
            for (col, width, style, msg) in lbls {
                let (ch, c_col) = match style {
                    LabelStyle::Primary => ('^', sev_color),
                    LabelStyle::Secondary => ('-', palette.cyan),
                };
                let spaces = " ".repeat(col.saturating_sub(1));
                let underline: String = std::iter::repeat_n(ch, width.clamp(1, 80)).collect();
                if msg.is_empty() {
                    out.push_str(&format!(
                        "{pad} {}|{} {spaces}{c_col}{underline}{}\n",
                        palette.blue, palette.reset, palette.reset
                    ));
                } else {
                    out.push_str(&format!(
                        "{pad} {}|{} {spaces}{c_col}{underline} {msg}{}\n",
                        palette.blue, palette.reset, palette.reset
                    ));
                }
            }
        }
    }

    out.push_str(&format!("{pad} {}|{}\n", palette.blue, palette.reset));
}

fn append_label_json_with_map(out: &mut String, lbl: &Label, map: &SourceMap) {
    let style = match lbl.style {
        LabelStyle::Primary => "primary",
        LabelStyle::Secondary => "secondary",
    };
    let (f, sl, sc, el, ec, sb, eb) = match resolve_label_in_map(map, lbl) {
        ResolvedLabel::Mapped(f, src, local) => {
            let (sl, sc) = local.line_col(src);
            let (el, ec) = local.end_line_col(src);
            (f, sl, sc, el, ec, local.start, local.end)
        }
        ResolvedLabel::Unmapped(f) => (f, 0, 0, 0, 0, lbl.span.start, lbl.span.end),
    };
    out.push_str(&format!(
        "{{\"style\":\"{style}\",\"file\":\"{}\",\"line\":{sl},\"col\":{sc},\"end_line\":{el},\"end_col\":{ec},\"start_byte\":{sb},\"end_byte\":{eb},\"message\":\"{}\"}}",
        json_escape(f),
        json_escape(&lbl.message),
    ));
}

fn render_suggestion_preview(
    out: &mut String,
    src: &str,
    sugg: &CodeSuggestion,
    gutter_w: usize,
    palette: &Palette,
) {
    if src.is_empty() || sugg.span.start > src.len() || sugg.span.end > src.len() {
        return;
    }
    let (s_line, _) = sugg.span.line_col(src);
    let (e_line, _) = sugg.span.end_line_col(src);
    let pad = " ".repeat(gutter_w);

    if s_line != e_line || sugg.replacement.contains('\n') {
        let shown = sugg.replacement.replace('\n', "\\n");
        out.push_str(&format!(
            "{pad} {}|{} {}try:{} `{shown}`\n",
            palette.blue, palette.reset, palette.green, palette.reset
        ));
        return;
    }

    // Find the byte boundaries of `s_line`.
    let line_start = src[..sugg.span.start]
        .rfind('\n')
        .map(|i| i + 1)
        .unwrap_or(0);
    let line_end = src[sugg.span.end..]
        .find('\n')
        .map(|i| sugg.span.end + i)
        .unwrap_or(src.len());
    let line_end_clean = if line_end > line_start && src.as_bytes()[line_end - 1] == b'\r' {
        line_end - 1
    } else {
        line_end
    };

    if sugg.span.end > line_end_clean || sugg.span.start < line_start {
        return;
    }

    let prefix = &src[line_start..sugg.span.start];
    let suffix = &src[sugg.span.end..line_end_clean];
    let patched = format!("{prefix}{}{suffix}", sugg.replacement);

    out.push_str(&format!(
        "{}{s_line:>gutter_w$} |{} {patched}\n",
        palette.blue, palette.reset
    ));

    let prefix_chars = prefix.chars().count();
    let repl_chars = sugg.replacement.chars().count();
    let spaces = " ".repeat(prefix_chars);
    if repl_chars > 0 {
        let marker: String = std::iter::repeat_n('+', repl_chars.min(80)).collect();
        out.push_str(&format!(
            "{pad} {}|{} {spaces}{}{marker}{}\n",
            palette.blue, palette.reset, palette.bold_green, palette.reset
        ));
    } else {
        out.push_str(&format!(
            "{pad} {}|{} {spaces}{}^{}\n",
            palette.blue, palette.reset, palette.bold_green, palette.reset
        ));
    }
}

fn split_lines_preserve(src: &str) -> Vec<&str> {
    if src.is_empty() {
        return Vec::new();
    }
    src.split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect()
}

fn digit_width(mut n: usize) -> usize {
    if n == 0 {
        return 1;
    }
    let mut w = 0;
    while n > 0 {
        w += 1;
        n /= 10;
    }
    w
}

struct Palette {
    reset: &'static str,
    bold: &'static str,
    bold_red: &'static str,
    bold_yellow: &'static str,
    bold_green: &'static str,
    green: &'static str,
    blue: &'static str,
    cyan: &'static str,
}

impl Palette {
    fn new(color: bool) -> Self {
        if color {
            Self {
                reset: "\x1b[0m",
                bold: "\x1b[1m",
                bold_red: "\x1b[1;31m",
                bold_yellow: "\x1b[1;33m",
                bold_green: "\x1b[1;32m",
                green: "\x1b[32m",
                blue: "\x1b[34m",
                cyan: "\x1b[36m",
            }
        } else {
            Self {
                reset: "",
                bold: "",
                bold_red: "",
                bold_yellow: "",
                bold_green: "",
                green: "",
                blue: "",
                cyan: "",
            }
        }
    }
}

/// Returns `true` when stderr is an interactive TTY and `NO_COLOR` is not set.
pub fn should_use_color() -> bool {
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }
    if let Ok(term) = std::env::var("TERM") {
        if term == "dumb" {
            return false;
        }
    }
    std::io::stderr().is_terminal()
}

/// Optimal String Alignment (Damerau-Levenshtein) edit distance between two strings.
/// Treats single adjacent transpositions (e.g. `lenght` -> `length`) as distance 1.
pub fn levenshtein(a: &str, b: &str) -> usize {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    let m = av.len();
    let n = bv.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(av[i - 1] != bv[j - 1]);
            let mut best = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && av[i - 1] == bv[j - 2] && av[i - 2] == bv[j - 1] {
                best = best.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = best;
        }
    }
    dp[m][n]
}

/// Return the top 1-2 closest candidate names to `name` using edit distance with a case-insensitive bonus.
pub fn did_you_mean<'a, I>(name: &str, candidates: I) -> Vec<&'a str>
where
    I: IntoIterator<Item = &'a str>,
{
    if name.is_empty() {
        return Vec::new();
    }
    let name_len = name.chars().count();
    let max_dist = if name_len <= 2 {
        1
    } else if name_len <= 5 {
        2
    } else {
        3
    };
    let name_lower = name.to_ascii_lowercase();

    let mut scored: Vec<(usize, usize, &'a str)> = Vec::new();
    for cand in candidates {
        if cand.is_empty() || cand == name {
            continue;
        }
        let cand_len = cand.chars().count();
        if cand_len.abs_diff(name_len) > max_dist {
            continue;
        }
        let cand_lower = cand.to_ascii_lowercase();
        let d_ci = levenshtein(&name_lower, &cand_lower);
        if d_ci > max_dist {
            continue;
        }
        // Reject wildly unrelated matches for short identifiers (except pure case mismatches).
        if d_ci > 0 && d_ci * 2 > name_len.max(cand_len) {
            continue;
        }
        let d_cs = levenshtein(name, cand);
        // Case-insensitive match gets a strong priority bonus over wrong-character edits.
        let score = d_ci * 4 + d_cs.saturating_sub(d_ci).min(2);
        scored.push((score, cand_len.abs_diff(name_len), cand));
    }

    scored.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(b.2)));

    let mut out: Vec<&'a str> = Vec::new();
    let mut best_score: Option<usize> = None;
    for (score, _, cand) in scored {
        if out.contains(&cand) {
            continue;
        }
        if let Some(bs) = best_score {
            // Only keep a 2nd suggestion if it has the same case-insensitive edit distance.
            if score > bs + 2 {
                break;
            }
        } else {
            best_score = Some(score);
        }
        out.push(cand);
        if out.len() >= 2 {
            break;
        }
    }
    out
}

/// Format 1-2 `did_you_mean` candidates into a concise phrase.
pub fn format_did_you_mean(suggestions: &[&str]) -> Option<String> {
    match suggestions {
        [] => None,
        [a] => Some(format!("did you mean `{a}`?")),
        [a, b, ..] => Some(format!("did you mean `{a}` or `{b}`?")),
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Diagnostic code catalog for `flint explain FNNN`.
pub fn explain_code(code: &str) -> Option<&'static str> {
    match code {
        "F101" => Some("F101: Syntax error — unexpected token or malformed construct."),
        "F102" => Some("F102: Module/import error — file not found, unknown package, or circular `use`."),
        "F201" => Some("F201: Type mismatch — expression type does not match expected type."),
        "F202" => Some("F202: Unknown identifier, function, struct, enum, field, or method."),
        "F203" => Some("F203: Non-exhaustive `match` — one or more enum variants are not handled."),
        "F210" => Some("F210: Effect violation — callee requires an effect not declared in the caller's `with { ... }` clause, or unknown effect name."),
        "F220" => Some("F220: Ownership / aliasing violation — variable used after `move`, or overlapping `inout` borrows."),
        "F221" => Some("F221: Disjointness violation — concurrent `spawn` writes to an array element not proven disjoint across loop iterations."),
        "F222" => Some("F222: Linear resource violation — `linear struct` or `Buf<T>` value was not consumed exactly once before scope exit."),
        "F223" => Some("F223: Borrowed view violation — slice/view escapes local owner or was invalidated by mutation/free of its owner."),
        "F301" => Some("F301: Tier-1 bounds proof failed — slice or array index could not be statically proven in-bounds (`0 <= i < len`)."),
        "F302" => Some("F302: Tier-1 range proof failed — value could not be statically proven within the declared integer range (`lo..=hi`)."),
        "F401" => Some("F401: Tier-2 formal proof failed — loop invariant, termination metric, theorem step, contradictory `requires`, or `ensures` postcondition failed in the proof kernel."),
        "F402" => Some("F402: Unverified `sorry` axiom — `sorry` is strictly rejected unless explicitly auditing WIP proofs with `--allow-sorry`."),
        "W401" => Some("W401: Satisfiability of `requires` preconditions could not be confirmed — neither a contradiction nor a concrete satisfying model was established."),
        _ => None,
    }
}

impl fmt::Display for Diag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}
