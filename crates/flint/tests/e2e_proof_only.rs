//! `flint explain --proof`: the cache, `--fn` and the times.
use std::process::{Command, Output};

const SRC: &str = "
lemma good(x: u64)
  requires x < 10
  ensures x + 1 <= 10
{ omega }
lemma wrong(x: u64)
  requires x < 10
  ensures x + 1 <= 9
{ omega }
";

fn explain(dir: &std::path::Path, args: &[&str]) -> (Output, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_flint"))
        .env("FLINT_STD", concat!(env!("CARGO_MANIFEST_DIR"), "/../../std"))
        .current_dir(dir)
        .args(["explain", "--proof"])
        .args(args)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    (out, text)
}

#[test]
fn explain_proof_can_prove_one_item_and_keeps_proofs() {
    let dir = std::env::temp_dir().join(format!("flint_proof_only_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("p.fl"), SRC).unwrap();

    let (out, text) = explain(&dir, &["--fn", "good", "p.fl"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(text.contains("proof of good only") && !text.contains("Certificate"), "{text}");
    assert!(text.contains("NOT A PROOF OF THE FILE: 1 other"), "{text}");
    assert!(text.contains("(0 proof(s) from the cache, 1 proved now)"), "{text}");

    // The false twin, by name and in the full file, also with a cache that has `good`.
    assert!(!explain(&dir, &["--fn", "wrong", "p.fl"]).0.status.success());
    assert!(!explain(&dir, &["--fn", "good", "--fn", "wrong", "p.fl"]).0.status.success());
    assert!(!explain(&dir, &["p.fl"]).0.status.success());
    assert!(!explain(&dir, &["--fn", "no_such_name", "p.fl"]).0.status.success());
    assert!(!explain(&dir, &["--fn", "good", "--emit-proof-trace", "t.json", "p.fl"]).0.status.success());

    std::fs::write(dir.join("p.fl"), SRC.replace("<= 9", "<= 10")).unwrap();
    let (out, text) = explain(&dir, &["p.fl"]);
    assert!(out.status.success() && text.contains("Certificate"), "{text}");
    assert!(text.contains("(1 proof(s) from the cache, 1 proved now)"), "{text}");
    assert!(!text.contains("NOT A PROOF"), "{text}");
    let (_, text) = explain(&dir, &["--no-cache", "p.fl"]);
    assert!(text.contains("(0 proof(s) from the cache, 2 proved now)"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}
