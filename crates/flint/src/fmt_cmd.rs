//! `flint fmt` CLI subcommand: format Flint source files in-place, check formatting,
//! emit unified diffs, or format from stdin.

use crate::{emit_diags, ErrorFormat};
use flint_syntax::fmt::format_source;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

const SKIP_DIRS: &[&str] = &[".git", "target", ".flint", "node_modules"];

pub(crate) fn cmd_fmt(args: &[String]) -> i32 {
    let mut check = false;
    let mut diff = false;
    let mut stdin_mode = false;
    let mut paths: Vec<String> = Vec::new();

    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                print_fmt_usage();
                return 0;
            }
            "--check" => check = true,
            "--diff" => diff = true,
            "--stdin" => stdin_mode = true,
            other if other.starts_with('-') => {
                eprintln!("flint fmt: unknown flag `{other}`");
                print_fmt_usage();
                return 1;
            }
            _ => paths.push(arg.clone()),
        }
    }

    if stdin_mode {
        if !paths.is_empty() {
            eprintln!("flint fmt: `--stdin` cannot be combined with file paths");
            return 1;
        }
        return run_stdin(check, diff);
    }

    if paths.is_empty() {
        paths.push(".".to_string());
    }

    let mut files: Vec<PathBuf> = Vec::new();
    for p in &paths {
        let path = Path::new(p);
        if !path.exists() {
            eprintln!("flint fmt: path not found: {p}");
            return 1;
        }
        if path.is_dir() {
            if let Err(e) = collect_fl_files(path, &mut files) {
                eprintln!("flint fmt: failed to scan `{p}`: {e}");
                return 1;
            }
        } else {
            files.push(path.to_path_buf());
        }
    }
    files.sort();
    files.dedup();

    let mut changed_count = 0usize;
    let mut error_count = 0usize;

    for file in &files {
        let display_path = normalize_display_path(file);
        let src = match std::fs::read_to_string(file) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("flint fmt: failed to read `{display_path}`: {e}");
                error_count += 1;
                continue;
            }
        };

        let formatted = match format_source(&src) {
            Ok(f) => f,
            Err(diag) => {
                emit_diags(&[diag], &display_path, &src, ErrorFormat::Human);
                error_count += 1;
                continue;
            }
        };

        if formatted == src {
            continue;
        }

        changed_count += 1;

        if diff {
            let text = unified_diff(&display_path, &src, &formatted);
            if write_stdout_ignoring_broken_pipe(text.as_bytes()).is_err() {
                error_count += 1;
                break;
            }
        }
        if check {
            if !diff {
                let line = format!("{display_path}\n");
                if write_stdout_ignoring_broken_pipe(line.as_bytes()).is_err() {
                    error_count += 1;
                    break;
                }
            }
        } else if !diff {
            if let Err(e) = std::fs::write(file, formatted.as_bytes()) {
                eprintln!("flint fmt: failed to write `{display_path}`: {e}");
                error_count += 1;
            }
        }
    }

    if error_count > 0 {
        return 1;
    }

    if check {
        if changed_count > 0 {
            return 1;
        }
        return 0;
    }

    if !diff {
        let noun = if changed_count == 1 { "file" } else { "files" };
        eprintln!("formatted {changed_count} {noun} (checked {} total)", files.len());
    }

    0
}

fn run_stdin(check: bool, diff: bool) -> i32 {
    let mut src = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut src) {
        eprintln!("flint fmt: failed to read stdin: {e}");
        return 1;
    }

    let formatted = match format_source(&src) {
        Ok(f) => f,
        Err(diag) => {
            emit_diags(&[diag], "<stdin>", &src, ErrorFormat::Human);
            return 1;
        }
    };

    if diff {
        if formatted != src {
            let text = unified_diff("<stdin>", &src, &formatted);
            if write_stdout_ignoring_broken_pipe(text.as_bytes()).is_err() {
                return 1;
            }
        }
        return if check && formatted != src { 1 } else { 0 };
    }

    if check {
        return if formatted != src { 1 } else { 0 };
    }

    if write_stdout_ignoring_broken_pipe(formatted.as_bytes()).is_err() {
        return 1;
    }
    0
}

fn write_stdout_ignoring_broken_pipe(bytes: &[u8]) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    match stdout.write_all(bytes) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(e) => {
            eprintln!("flint fmt: failed to write stdout: {e}");
            Err(e)
        }
    }
}

fn print_fmt_usage() {
    eprintln!(
        "usage: flint fmt [--check] [--diff] [--stdin] [path...]\n\
         \n\
         Format Flint source files in canonical 2-space style.\n\
         \n\
         Options:\n\
         \t--check   Check formatting without writing files (exit 1 if changes needed)\n\
         \t--diff    Print unified diff for files needing formatting (does not write files)\n\
         \t--stdin   Read Flint source from stdin and write formatted output to stdout\n\
         \n\
         If no paths are provided, recursively formats all `*.fl` files under `.`\n\
         (skipping `.git`, `target`, `.flint`, and `node_modules`)."
    );
}

fn normalize_display_path(path: &Path) -> String {
    let s = path.to_string_lossy();
    if let Some(stripped) = s.strip_prefix("./") {
        stripped.to_string()
    } else {
        s.into_owned()
    }
}

fn collect_fl_files(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if path.is_dir() && SKIP_DIRS.contains(&name) {
                continue;
            }
        }
        entries.push(path);
    }
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_fl_files(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("fl") {
            out.push(path);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-Dependency Unified Diff Generator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffOp<'a> {
    Equal(&'a str),
    Delete(&'a str),
    Insert(&'a str),
}

fn split_lines(s: &str) -> Vec<&str> {
    if s.is_empty() {
        return Vec::new();
    }
    s.split('\n')
        .collect::<Vec<_>>()
        .into_iter()
        .enumerate()
        .filter(|(i, line)| !(*i > 0 && line.is_empty() && s.ends_with('\n') && *i == s.matches('\n').count()))
        .map(|(_, line)| line)
        .collect()
}

pub(crate) fn unified_diff(path: &str, old: &str, new: &str) -> String {
    let old_lines = split_lines(old);
    let new_lines = split_lines(new);

    // Strip common prefix and suffix to shrink the DP window.
    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix + prefix < old_lines.len()
        && suffix + prefix < new_lines.len()
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let old_mid = &old_lines[prefix..old_lines.len() - suffix];
    let new_mid = &new_lines[prefix..new_lines.len() - suffix];

    let mut ops: Vec<DiffOp<'_>> = Vec::with_capacity(old_lines.len() + new_lines.len());
    for &l in &old_lines[..prefix] {
        ops.push(DiffOp::Equal(l));
    }

    if old_mid.len().saturating_mul(new_mid.len()) <= 2_000_000 {
        compute_lcs_ops(old_mid, new_mid, &mut ops);
    } else {
        // Fallback for gigantic files: emit middle block directly without O(N*M) allocation.
        for &l in old_mid {
            ops.push(DiffOp::Delete(l));
        }
        for &l in new_mid {
            ops.push(DiffOp::Insert(l));
        }
    }

    for &l in &old_lines[old_lines.len() - suffix..] {
        ops.push(DiffOp::Equal(l));
    }

    render_unified_hunks(path, &ops, 3)
}

fn compute_lcs_ops<'a>(a: &[&'a str], b: &[&'a str], out: &mut Vec<DiffOp<'a>>) {
    let n = a.len();
    let m = b.len();
    let cols = m + 1;
    let mut dp = vec![0u32; (n + 1) * cols];

    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i * cols + j] = if a[i] == b[j] {
                dp[(i + 1) * cols + (j + 1)] + 1
            } else {
                dp[(i + 1) * cols + j].max(dp[i * cols + (j + 1)])
            };
        }
    }

    let mut i = 0usize;
    let mut j = 0usize;
    while i < n && j < m {
        if a[i] == b[j] {
            out.push(DiffOp::Equal(a[i]));
            i += 1;
            j += 1;
        } else if dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)] {
            out.push(DiffOp::Delete(a[i]));
            i += 1;
        } else {
            out.push(DiffOp::Insert(b[j]));
            j += 1;
        }
    }
    while i < n {
        out.push(DiffOp::Delete(a[i]));
        i += 1;
    }
    while j < m {
        out.push(DiffOp::Insert(b[j]));
        j += 1;
    }
}

fn render_unified_hunks(path: &str, ops: &[DiffOp<'_>], context: usize) -> String {
    let change_indices: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter(|(_, op)| !matches!(op, DiffOp::Equal(_)))
        .map(|(i, _)| i)
        .collect();

    if change_indices.is_empty() {
        return String::new();
    }

    // Merge change ranges with `context` lines before and after.
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for idx in change_indices {
        let start = idx.saturating_sub(context);
        let end = (idx + context + 1).min(ops.len());
        if let Some(last) = ranges.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        ranges.push((start, end));
    }

    let mut out = String::new();
    out.push_str(&format!("--- a/{path}\n+++ b/{path}\n"));

    for (start, end) in ranges {
        let mut old_line = 1usize;
        let mut new_line = 1usize;
        for op in &ops[..start] {
            match op {
                DiffOp::Equal(_) => {
                    old_line += 1;
                    new_line += 1;
                }
                DiffOp::Delete(_) => old_line += 1,
                DiffOp::Insert(_) => new_line += 1,
            }
        }

        let mut old_count = 0usize;
        let mut new_count = 0usize;
        for op in &ops[start..end] {
            match op {
                DiffOp::Equal(_) => {
                    old_count += 1;
                    new_count += 1;
                }
                DiffOp::Delete(_) => old_count += 1,
                DiffOp::Insert(_) => new_count += 1,
            }
        }

        let old_hdr_line = if old_count == 0 { old_line.saturating_sub(1) } else { old_line };
        let new_hdr_line = if new_count == 0 { new_line.saturating_sub(1) } else { new_line };
        out.push_str(&format!(
            "@@ -{old_hdr_line},{old_count} +{new_hdr_line},{new_count} @@\n"
        ));

        for op in &ops[start..end] {
            match op {
                DiffOp::Equal(l) => {
                    out.push(' ');
                    out.push_str(l);
                    out.push('\n');
                }
                DiffOp::Delete(l) => {
                    out.push('-');
                    out.push_str(l);
                    out.push('\n');
                }
                DiffOp::Insert(l) => {
                    out.push('+');
                    out.push_str(l);
                    out.push('\n');
                }
            }
        }
    }

    out
}
