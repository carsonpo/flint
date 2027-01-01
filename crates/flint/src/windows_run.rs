//! Run the tests of an `x86_64-windows` program: directly on Windows, with the command in
//! `FLINT_WINDOWS_RUNNER`, or with Wine in a Docker container.
//!
//! - `FLINT_WINDOWS_RUNNER="wine"` runs `wine test.exe N` for each test. The value may have
//!   arguments, separated by spaces.
//! - `FLINT_WINE_IMAGE` names the Docker image. All tests run in one container, because Docker and
//!   Wine need seconds to start.

use crate::test_runner::{execute_tests_with_jobs, run_single_command, TestRunOutcome};
use std::path::Path;
use std::process::Command;

const DEFAULT_IMAGE: &str = "flint-wine-test";

/// Runs in the container as `run.sh COUNT JOBS`, and leaves `out.N`, `err.N` and `res.N` (exit
/// code and milliseconds). The emulator that runs x86-64 containers on Apple silicon sometimes
/// stops a program with the message in the `grep`, before the program starts; only that failure
/// is tried again.
const SCRIPT: &str = r#"#!/bin/bash
export WINEDEBUG="${WINEDEBUG:--all}"
export LANG=C.UTF-8 # Wine keeps file names in the character set of the system.
cd /w
one() {
  for try in 1 2 3 4 5 6; do
    t0=$(date +%s%N)
    timeout 300 wine test.exe "$1" > "out.$1" 2> "err.$1" < /dev/null
    code=$?
    t1=$(date +%s%N)
    if [ $code -eq 0 ] || ! grep -q x86_avx_state_ptr "err.$1"; then break; fi
  done
  sed -i '/x86_avx_state_ptr/d' "err.$1"
  echo "$code $(( (t1 - t0) / 1000000 ))" > "res.$1"
}
export -f one
wineserver -p
wine cmd /c rem > /dev/null 2>&1
seq 0 $(($1 - 1)) | xargs -P "$2" -I{} bash -c 'one {}'
wineserver -k
"#;

/// Run test 0 to `count - 1` of the program `dir/test.exe`.
pub(crate) fn run_tests(dir: &Path, count: usize, jobs: usize) -> Result<Vec<TestRunOutcome>, String> {
    let exe = dir.join("test.exe");
    let runner = std::env::var("FLINT_WINDOWS_RUNNER").unwrap_or_default();
    let prefix: Vec<&str> = runner.split_whitespace().collect();
    if cfg!(windows) || !prefix.is_empty() {
        return Ok(execute_tests_with_jobs(count, jobs, |idx| {
            let mut cmd = match prefix.split_first() {
                Some((program, args)) => {
                    let mut c = Command::new(program);
                    c.args(args).arg(&exe);
                    c
                }
                None => Command::new(&exe),
            };
            cmd.arg(idx.to_string());
            run_single_command(cmd)
        }));
    }

    std::fs::write(dir.join("run.sh"), SCRIPT).map_err(|e| format!("error writing run.sh: {e}"))?;
    let image = std::env::var("FLINT_WINE_IMAGE").unwrap_or_else(|_| DEFAULT_IMAGE.to_string());
    let out = Command::new("docker")
        .args(["run", "--rm", "--platform", "linux/amd64", "-v"])
        .arg(format!("{}:/w", dir.display()))
        .args([image.as_str(), "bash", "/w/run.sh", &count.to_string(), &jobs.to_string()])
        .output()
        .map_err(|e| format!("cannot start docker (or set FLINT_WINDOWS_RUNNER): {e}"))?;
    let read = |name: String| {
        std::fs::read(dir.join(name)).map(|b| String::from_utf8_lossy(&b).into_owned())
    };
    (0..count)
        .map(|idx| {
            let result = read(format!("res.{idx}")).map_err(|_| {
                let err = String::from_utf8_lossy(&out.stderr);
                format!("the container `{image}` did not run the tests: {}", err.trim())
            })?;
            let mut parts = result.split_whitespace();
            let code: i32 = parts.next().and_then(|c| c.parse().ok()).unwrap_or(-1);
            Ok(TestRunOutcome {
                passed: code == 0,
                elapsed_ms: parts.next().and_then(|m| m.parse().ok()).unwrap_or(0.0),
                status_desc: if code == 0 { "ok".to_string() } else { format!("exit code {code}") },
                stdout: read(format!("out.{idx}")).unwrap_or_default(),
                stderr: read(format!("err.{idx}")).unwrap_or_default(),
            })
        })
        .collect()
}
