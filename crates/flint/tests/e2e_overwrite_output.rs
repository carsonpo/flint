//! A build over a program that ran must make a program that runs (see `write_program`).
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::process::Command;

fn build(dir: &std::path::Path, value: u32) {
    let src = dir.join("p.fl");
    let text = format!("fn main() -> i32 {{\n  provide {{ Fs }} {{ Fs.print_u64({value}) }}\n  return 0\n}}\n");
    std::fs::write(&src, text).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_flint"))
        .env("FLINT_STD", concat!(env!("CARGO_MANIFEST_DIR"), "/../../std"))
        .args(["build", "p.fl", "-o", "link"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn a_build_replaces_the_output_file_and_keeps_a_symbolic_link() {
    let dir = std::env::temp_dir().join(format!("flint_overwrite_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let real = dir.join("real");
    std::fs::write(&real, "old").unwrap();
    std::os::unix::fs::symlink("real", dir.join("link")).unwrap();
    // The third build is the same as the first, so it comes from the build cache.
    for value in [1, 2, 1] {
        let old = std::fs::File::open(&real).unwrap();
        build(&dir, value);
        let new = std::fs::metadata(&real).unwrap();
        assert_ne!(new.ino(), old.metadata().unwrap().ino(), "the build wrote into the old file");
        assert_eq!(new.permissions().mode() & 0o777, 0o755);
        assert!(std::fs::symlink_metadata(dir.join("link")).unwrap().is_symlink());
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            let out = Command::new(&real).output().unwrap();
            assert!(out.status.success(), "{:?}", out.status);
            assert_eq!(String::from_utf8_lossy(&out.stdout).lines().next(), Some(&*value.to_string()));
        }
    }
    let left: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.unwrap().file_name().into_string().ok())
        .filter(|n| n.ends_with(".tmp"))
        .collect();
    assert!(left.is_empty(), "temporary files stay: {left:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
