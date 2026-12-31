//! Computes a deterministic SHA-256 fingerprint of all Flint compiler sources so every
//! build, check, dep, incremental-module, and formal-proof cache key automatically
//! invalidates whenever any compiler or prover source changes.

#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "src/sha256.rs"]
mod sha256;

use sha256::Sha256;
use std::path::{Path, PathBuf};

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .unwrap_or(&manifest_dir)
        .to_path_buf();

    let mut files: Vec<PathBuf> = Vec::new();
    let root_toml = workspace_root.join("Cargo.toml");
    if root_toml.exists() {
        files.push(root_toml);
    }
    let build_rs = manifest_dir.join("build.rs");
    if build_rs.exists() {
        files.push(build_rs);
    }

    let crates_dir = workspace_root.join("crates");
    if crates_dir.is_dir() {
        println!("cargo:rerun-if-changed={}", crates_dir.display());
        if let Ok(rd) = std::fs::read_dir(&crates_dir) {
            let mut crate_dirs: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            crate_dirs.sort();
            for cdir in crate_dirs {
                let ctoml = cdir.join("Cargo.toml");
                if ctoml.exists() {
                    files.push(ctoml);
                }
                let src_dir = cdir.join("src");
                if src_dir.is_dir() {
                    collect_rs_files(&src_dir, &mut files);
                }
            }
        }
    }

    files.sort();
    files.dedup();

    let mut hasher = Sha256::new();
    for path in &files {
        println!("cargo:rerun-if-changed={}", path.display());
        let rel = path.strip_prefix(&workspace_root).unwrap_or(path);
        hasher.update(rel.to_string_lossy().as_bytes());
        hasher.update(&[0u8]);
        if let Ok(bytes) = std::fs::read(path) {
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        }
    }
    let digest = Sha256::hex(&hasher.finalize());
    println!("cargo:rustc-env=FLINT_COMPILER_FINGERPRINT={}", &digest[..32]);
}
