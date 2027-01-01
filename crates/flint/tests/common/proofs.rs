//! Prove a program with the compiler, and check the trace with `flint-check-proof`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn run(dir: &Path, bin: &str, args: &[&str]) -> (bool, String) {
    let exe = Path::new(env!("CARGO_BIN_EXE_flint")).with_file_name(bin);
    let out = Command::new(exe).current_dir(dir).args(args).output().unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

fn write(name: &str, src: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("flint_proofs_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("main.fl"), src).unwrap();
    d
}

const TRACE: [&str; 6] = ["explain", "--proof", "--no-cache", "--emit-proof-trace", "t.json", "main.fl"];

/// `check`, `explain --proof` and the independent checker all accept `src`.
pub fn accept(name: &str, src: &str) {
    let d = write(name, src);
    for (bin, args) in [
        ("flint", &["check", "--no-cache", "main.fl"][..]),
        ("flint", &TRACE[..]),
        ("flint-check-proof", &["t.json", "--source", "main.fl"][..]),
    ] {
        let (ok, msg) = run(&d, bin, args);
        assert!(ok, "{name}: {bin} {}\n{msg}", args[0]);
    }
}

/// `check` and `explain --proof` both refuse `src`, because a condition is not proved. The
/// independent checker then refuses the trace of `good`, which is `src` with a true condition.
pub fn reject(name: &str, good: &str, src: &str) {
    let d = write(name, src);
    for args in [&["check", "--no-cache", "main.fl"][..], &TRACE[..]] {
        let (ok, msg) = run(&d, "flint", args);
        assert!(!ok && msg.contains("error[F401]"), "{name}: {}\n{msg}", args[0]);
    }
    let d = write(&format!("{name}_forged"), good);
    let (ok, msg) = run(&d, "flint", &TRACE);
    assert!(ok, "{name}: the true program\n{msg}");
    std::fs::write(d.join("main.fl"), src).unwrap();
    let (ok, msg) = run(&d, "flint-check-proof", &["t.json", "--source", "main.fl"]);
    assert!(!ok && msg.contains("FAIL"), "{name}: the checker\n{msg}");
}

/// Accept `template` with `yes` in place of `@`, and refuse it with `no`.
pub fn twin(name: &str, template: &str, yes: &str, no: &str) {
    let good = template.replace('@', yes);
    accept(name, &good);
    reject(&format!("{name}_false"), &good, &template.replace('@', no));
}
