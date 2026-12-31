#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    pub const fn merge(self, other: Self) -> Self {
        let start = if self.start < other.start { self.start } else { other.start };
        let end = if self.end > other.end { self.end } else { other.end };
        Self { start, end }
    }

    /// 1-based `(line, col)` of `self.start` in `src`.
    pub fn line_col(self, src: &str) -> (usize, usize) {
        byte_offset_line_col(src, self.start)
    }

    /// 1-based `(line, col)` of `self.end` in `src` (never before `self.start`).
    pub fn end_line_col(self, src: &str) -> (usize, usize) {
        let end = self.end.max(self.start).min(src.len());
        byte_offset_line_col(src, end)
    }
}

/// A single source file registered in a [`SourceMap`] at a disjoint virtual byte offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFile {
    pub path: String,
    pub src: String,
    pub base_offset: usize,
    pub len: usize,
}

/// Maps disjoint virtual byte-offset [`Span`]s across multiple loaded source files back
/// to exact per-file paths, source texts, and file-local byte offsets.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SourceMap {
    files: Vec<SourceFile>,
    next_offset: usize,
}

impl SourceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn single(path: impl Into<String>, src: impl Into<String>) -> Self {
        let mut map = Self::new();
        map.add_file(path, src);
        map
    }

    /// Register a file and return its disjoint virtual `base_offset`.
    /// Each file occupies the inclusive virtual range `[base_offset ..= base_offset + len]`,
    /// with a 1-byte sentinel gap before the next file so EOF spans never collide.
    pub fn add_file(&mut self, path: impl Into<String>, src: impl Into<String>) -> usize {
        let src = src.into();
        let base = self.next_offset;
        let len = src.len();
        self.files.push(SourceFile {
            path: path.into(),
            src,
            base_offset: base,
            len,
        });
        self.next_offset = base + len + 1;
        base
    }

    pub fn files(&self) -> &[SourceFile] {
        &self.files
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    pub fn primary_file(&self) -> Option<&SourceFile> {
        self.files.first()
    }

    /// Look up a virtual byte offset, returning `(file, local_byte_offset)`.
    pub fn lookup_offset(&self, offset: usize) -> Option<(&SourceFile, usize)> {
        if self.files.is_empty() {
            return None;
        }
        let idx = self.files.partition_point(|f| f.base_offset <= offset);
        if idx == 0 {
            return None;
        }
        let f = &self.files[idx - 1];
        let local = offset - f.base_offset;
        if local <= f.len {
            Some((f, local))
        } else {
            None
        }
    }

    /// Look up a virtual [`Span`], returning `(file, local_span)`.
    pub fn lookup_span(&self, span: Span) -> Option<(&SourceFile, Span)> {
        let (f, local_start) = self.lookup_offset(span.start)?;
        let local_end = span
            .end
            .saturating_sub(f.base_offset)
            .min(f.len)
            .max(local_start);
        Some((f, Span::new(local_start, local_end)))
    }

    /// Find a registered file by exact stored path.
    pub fn lookup_by_path(&self, path: &str) -> Option<&SourceFile> {
        self.files.iter().find(|f| f.path == path)
    }

    /// Look up a virtual [`Span`], falling back to the primary (first) file if out of range.
    pub fn lookup_span_or_fallback(&self, span: Span) -> (&str, &str, Span) {
        if let Some((f, local)) = self.lookup_span(span) {
            return (&f.path, &f.src, local);
        }
        if let Some(first) = self.files.first() {
            let local = if self.files.len() == 1 {
                span
            } else {
                Span::default()
            };
            return (&first.path, &first.src, local);
        }
        ("<unknown>", "", Span::default())
    }
}

/// 1-based `(line, col)` for a byte offset in `src`.
pub fn byte_offset_line_col(src: &str, offset: usize) -> (usize, usize) {
    let target = offset.min(src.len());
    let mut line = 1usize;
    let mut col = 1usize;
    for (idx, b) in src.bytes().enumerate() {
        if idx >= target {
            break;
        }
        if b == b'\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}
