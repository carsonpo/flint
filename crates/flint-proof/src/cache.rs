//! Proof results on disk, one file for each content hash (see `deps`).

use crate::ActiveWorkerGuard;
use std::path::Path;

/// What the cache keeps about a proof that closed with no `sorry`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Entry {
    pub obligations: Vec<String>,
    pub lemmas: Vec<String>,
    /// Messages of the `W401` warnings of the item. Their position is always its `requires`.
    pub warnings: Vec<String>,
}

const HEADER: &str = "flint-proof-cache 2";

impl Entry {
    fn to_text(&self) -> String {
        let mut s = format!("{HEADER}\n");
        for (tag, list) in [('o', &self.obligations), ('l', &self.lemmas), ('w', &self.warnings)] {
            for v in list {
                s.push(tag);
                s.push(' ');
                s.push_str(&v.replace('\\', "\\\\").replace('\n', "\\n"));
                s.push('\n');
            }
        }
        s.push_str("end\n");
        s
    }

    /// `None` if the file is not complete: then the proof runs again.
    fn from_text(text: &str) -> Option<Entry> {
        let mut lines = text.strip_suffix("\nend\n")?.split('\n');
        if lines.next()? != HEADER {
            return None;
        }
        let mut e = Entry::default();
        for line in lines {
            let (tag, rest) = line.split_once(' ')?;
            let mut v = String::with_capacity(rest.len());
            let mut it = rest.chars();
            while let Some(c) = it.next() {
                match c {
                    '\\' => v.push(if it.next()? == 'n' { '\n' } else { '\\' }),
                    c => v.push(c),
                }
            }
            match tag {
                "o" => e.obligations.push(v),
                "l" => e.lemmas.push(v),
                "w" => e.warnings.push(v),
                _ => return None,
            }
        }
        Some(e)
    }
}

pub(crate) fn load(dir: Option<&Path>, hash: &str) -> Option<Entry> {
    Entry::from_text(&std::fs::read_to_string(dir?.join(format!("{hash}.ok"))).ok()?)
}

/// Failure to write is not an error: the next run proves the item again.
pub(crate) fn store(dir: Option<&Path>, hash: &str, entry: &Entry) {
    let Some(dir) = dir else { return };
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // Write, then rename, so that another `flint` never reads a part of a file.
    let tmp = dir.join(format!("{hash}.{}.{n}.tmp", std::process::id()));
    let _ = std::fs::create_dir_all(dir);
    if std::fs::write(&tmp, entry.to_text()).is_ok()
        && std::fs::rename(&tmp, dir.join(format!("{hash}.ok"))).is_err()
    {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Run `f` for `0..n` on `workers` threads and give the results in order. `cost` is an estimate:
/// the items with the highest cost start first, so that one of them does not start last.
pub(crate) fn run_parallel<T: Send>(
    n: usize,
    workers: usize,
    cost: impl Fn(usize) -> usize,
    f: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let workers = workers.min(n);
    if workers <= 1 {
        return (0..n).map(f).collect();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(cost(i)));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..workers)
            .map(|_| {
                let (order, next, f) = (&order, &next, &f);
                s.spawn(move || {
                    let _guard = ActiveWorkerGuard::new(1);
                    let mut done = Vec::new();
                    while let Some(&i) =
                        order.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        done.push((i, f(i)));
                    }
                    done
                })
            })
            .collect();
        for t in threads {
            match t.join() {
                Ok(done) => done.into_iter().for_each(|(i, v)| out[i] = Some(v)),
                Err(p) => std::panic::resume_unwind(p),
            }
        }
    });
    out.into_iter().map(|v| v.expect("each job gives one result")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_survives_a_round_trip_and_a_cut_file_is_refused() {
        let e = Entry {
            obligations: vec!["a\nb [omega]".into(), "c\\n".into(), String::new()],
            lemmas: vec!["l".into()],
            warnings: vec!["w `x`".into()],
        };
        let text = e.to_text();
        assert_eq!(Entry::from_text(&text), Some(e));
        for cut in 0..text.len() {
            assert_eq!(Entry::from_text(&text[..cut]), None, "cut at {cut}");
        }
    }
}
