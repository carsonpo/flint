//! `flint test` runner with substring filtering (`--filter`/`-f`), `--list`, and
//! crash-isolated multi-core parallel execution (`--jobs`/`-j`).

use crate::*;
use flint_ir::lower_to_ssa_with_selected_tests_for_target;
use flint_syntax::Item;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const TEST_USAGE: &str = "usage: flint test <file> [--filter|-f <substr>]... [--list] [--jobs|-j <N>] [--target arm64|arm64-linux|x86_64-linux|x86_64-windows|wasm32] [--simd sse2|avx2|avx512|auto] [--cfg <name>]... [--error-format=human|json]";

fn print_test_usage() {
    eprintln!(
        "{TEST_USAGE}\n\
         \n\
         Compile and run `test \"...\"` blocks with crash-isolated per-test processes.\n\
         \n\
         Options:\n\
         \t-f, --filter <substr>       Run only tests whose name contains <substr> (repeatable)\n\
         \t--list                      List matching test names without executing them\n\
         \t-j, --jobs <N>              Run up to <N> tests in parallel (default: 1)\n\
         \t--target <arch>             Target: arm64 (macOS), arm64-linux, x86_64-linux, x86_64-windows, or wasm32 (default: this computer)\n\
         \t--simd <level>              x86-64 SIMD level: sse2 (default), avx2, avx512, or auto\n\
         \t--cfg <name>                Enable a conditional `@cfg(<name>)` flag (repeatable)\n\
         \t--error-format=human|json   Diagnostic output format (default: human)\n\
         \t-h, --help                  Show this help message"
    );
}

#[derive(Debug)]
struct TestCliOpts<'a> {
    file: &'a str,
    target: &'static str,
    simd_opt: &'a str,
    extra_cfgs: Vec<String>,
    diag_fmt: ErrorFormat,
    filters: Vec<String>,
    list: bool,
    jobs: usize,
}

#[derive(Debug)]
pub(crate) struct TestRunOutcome {
    pub(crate) passed: bool,
    pub(crate) elapsed_ms: f64,
    pub(crate) status_desc: String,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
}

fn parse_target_value(t: &str) -> Result<&'static str, String> {
    match t {
        "arm64" => Ok("arm64"),
        "native" => Ok(HOST_TARGET),
        "wasm" | "wasm32" => Ok("wasm32"),
        "x86_64-linux" | "x86_64" | "linux" => Ok("x86_64-linux"),
        "arm64-linux" | "aarch64-linux" => Ok("arm64-linux"),
        "x86_64-windows" | "windows" => Ok("x86_64-windows"),
        other => Err(format!("unsupported test target `{other}`")),
    }
}

fn parse_jobs_value(val: &str) -> Result<usize, String> {
    match val.parse::<usize>() {
        Ok(n) if n >= 1 => Ok(n),
        _ => Err(format!(
            "invalid value for `--jobs`: `{val}` (expected positive integer >= 1)"
        )),
    }
}

fn parse_test_args<'a>(args: &'a [String]) -> Result<TestCliOpts<'a>, String> {
    let mut file: Option<&'a str> = None;
    let mut target: &'static str = HOST_TARGET;
    let mut simd_opt: &'a str = "sse2";
    let mut extra_cfgs: Vec<String> = Vec::new();
    let mut diag_fmt = ErrorFormat::Human;
    let mut filters: Vec<String> = Vec::new();
    let mut list = false;
    let mut jobs: usize = 1;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some(val) = a.strip_prefix("--error-format=") {
            diag_fmt = parse_error_format(val)?;
        } else if let Some(val) = a.strip_prefix("--filter=") {
            filters.push(val.to_string());
        } else if let Some(val) = a.strip_prefix("-f=") {
            filters.push(val.to_string());
        } else if let Some(val) = a.strip_prefix("--jobs=") {
            jobs = parse_jobs_value(val)?;
        } else if let Some(val) = a.strip_prefix("-j=") {
            jobs = parse_jobs_value(val)?;
        } else if let Some(val) = a.strip_prefix("--target=") {
            target = parse_target_value(val)?;
        } else if let Some(val) = a.strip_prefix("--simd=") {
            simd_opt = val;
        } else if let Some(val) = a.strip_prefix("--cfg=") {
            extra_cfgs.push(val.to_string());
        } else {
            match a {
                "--error-format" => {
                    i += 1;
                    let Some(val) = args.get(i) else {
                        return Err(
                            "missing value for `--error-format` (expected `human` or `json`)"
                                .to_string(),
                        );
                    };
                    diag_fmt = parse_error_format(val)?;
                }
                "--filter" | "-f" => {
                    i += 1;
                    let Some(val) = args.get(i) else {
                        return Err(format!("missing value for `{a}`"));
                    };
                    filters.push(val.clone());
                }
                "--list" => {
                    list = true;
                }
                "--jobs" | "-j" => {
                    i += 1;
                    let Some(val) = args.get(i) else {
                        return Err(format!("missing value for `{a}`"));
                    };
                    jobs = parse_jobs_value(val)?;
                }
                "--target" => {
                    i += 1;
                    let Some(t) = args.get(i) else {
                        return Err("missing value for `--target`".to_string());
                    };
                    target = parse_target_value(t)?;
                }
                "--simd" => {
                    i += 1;
                    let Some(s) = args.get(i) else {
                        return Err("missing value for `--simd`".to_string());
                    };
                    simd_opt = s.as_str();
                }
                "--cfg" => {
                    i += 1;
                    let Some(c) = args.get(i) else {
                        return Err("missing value for `--cfg`".to_string());
                    };
                    extra_cfgs.push(c.clone());
                }
                s if !s.starts_with('-') && file.is_none() => file = Some(s),
                other => {
                    return Err(format!("unknown option `{other}`"));
                }
            }
        }
        i += 1;
    }

    let Some(file) = file else {
        return Err(TEST_USAGE.to_string());
    };

    Ok(TestCliOpts {
        file,
        target,
        simd_opt,
        extra_cfgs,
        diag_fmt,
        filters,
        list,
        jobs,
    })
}

fn format_exit_status(status: std::process::ExitStatus) -> String {
    if let Some(code) = status.code() {
        format!("exit code {code}")
    } else {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            if let Some(sig) = status.signal() {
                return format!("terminated by signal {sig}");
            }
        }
        "terminated abnormally".to_string()
    }
}

pub(crate) fn run_single_command(mut cmd: Command) -> TestRunOutcome {
    let t0 = Instant::now();
    match cmd.output() {
        Ok(out) => {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let passed = out.status.success();
            let status_desc = if passed {
                "ok".to_string()
            } else {
                format_exit_status(out.status)
            };
            TestRunOutcome {
                passed,
                elapsed_ms,
                status_desc,
                stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
            }
        }
        Err(e) => TestRunOutcome {
            passed: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            status_desc: format!("failed to execute: {e}"),
            stdout: String::new(),
            stderr: String::new(),
        },
    }
}

pub(crate) fn execute_tests_with_jobs<F>(count: usize, jobs: usize, runner: F) -> Vec<TestRunOutcome>
where
    F: Fn(usize) -> TestRunOutcome + Sync,
{
    let workers = jobs.min(count).max(1);
    if workers <= 1 {
        return (0..count).map(runner).collect();
    }

    let next_idx = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<TestRunOutcome>>> = (0..count).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|s| {
        for _ in 0..workers {
            let next_ref = &next_idx;
            let slots_ref = &slots;
            let runner_ref = &runner;
            s.spawn(move || loop {
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= count {
                    break;
                }
                let outcome = runner_ref(idx);
                *slots_ref[idx].lock().unwrap() = Some(outcome);
            });
        }
    });

    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("missing test outcome"))
        .collect()
}

struct RunMeta<'a> {
    target: &'a str,
    filtered_out: usize,
    has_filters: bool,
    jobs: usize,
    compile_ms: f64,
    run_ms: f64,
}

fn report_outcomes(
    meta: &RunMeta<'_>,
    test_names: &[(String, String)],
    outcomes: &[TestRunOutcome],
) -> i32 {
    let target = meta.target;
    let mut passed = 0usize;
    let mut failed = 0usize;

    for ((_, name), outcome) in test_names.iter().zip(outcomes.iter()) {
        if outcome.passed {
            passed += 1;
            println!("  [PASS {target}] {name} ({:.2} ms)", outcome.elapsed_ms);
        } else {
            failed += 1;
            println!(
                "  [FAIL {target}] {name} ({}, {:.2} ms)",
                outcome.status_desc, outcome.elapsed_ms
            );
        }
    }

    if failed > 0 {
        println!("\nFailures:");
        for ((_, name), outcome) in test_names.iter().zip(outcomes.iter()) {
            if outcome.passed {
                continue;
            }
            println!("  - {name}: {}", outcome.status_desc);
            let err_trim = outcome.stderr.trim();
            if !err_trim.is_empty() {
                for line in err_trim.lines() {
                    println!("      stderr: {line}");
                }
            }
            let out_trim = outcome.stdout.trim();
            if !out_trim.is_empty() {
                for line in out_trim.lines() {
                    println!("      stdout: {line}");
                }
            }
        }
    }

    let filter_part = if meta.filtered_out > 0 || meta.has_filters {
        format!("; {} filtered out", meta.filtered_out)
    } else {
        String::new()
    };
    let jobs_part = if meta.jobs > 1 {
        format!(", jobs {}", meta.jobs)
    } else {
        String::new()
    };

    if failed == 0 {
        println!(
            "OK: {passed} test(s) passed; 0 failed{filter_part} on {target} (compile {:.2} ms, run {:.2} ms{jobs_part})",
            meta.compile_ms, meta.run_ms
        );
        0
    } else {
        println!(
            "FAIL: {passed} test(s) passed; {failed} failed{filter_part} on {target} (compile {:.2} ms, run {:.2} ms{jobs_part})",
            meta.compile_ms, meta.run_ms
        );
        1
    }
}

pub(crate) fn cmd_test(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_test_usage();
        return 0;
    }
    let opts = match parse_test_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let tcfg = match resolve_target_config(opts.target, opts.simd_opt) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let src = match std::fs::read_to_string(opts.file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error reading `{}`: {e}", opts.file);
            return 1;
        }
    };

    let t0 = Instant::now();
    let loaded =
        match load_program_with_map(Path::new(opts.file), None, tcfg, &opts.extra_cfgs, false) {
            Ok(p) => p,
            Err(e) => {
                emit_diags_with_map(&[e.diag], &e.source_map, opts.file, &src, opts.diag_fmt);
                return 1;
            }
        };
    let prog = loaded.program;
    let source_map = loaded.source_map;
    let checked = match check_for_target(&prog, tcfg) {
        Ok(c) => c,
        Err(ds) => {
            emit_diags_with_map(&ds, &source_map, opts.file, &src, opts.diag_fmt);
            return 1;
        }
    };

    let all_tests: Vec<(usize, String)> = checked
        .mono_program
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Test(t) => Some(t.name.clone()),
            _ => None,
        })
        .enumerate()
        .collect();

    let matched: Vec<(usize, String)> = if opts.filters.is_empty() {
        all_tests.clone()
    } else {
        all_tests
            .iter()
            .filter(|(_, name)| opts.filters.iter().any(|pat| name.contains(pat.as_str())))
            .cloned()
            .collect()
    };
    let filtered_out = all_tests.len() - matched.len();
    let has_filters = !opts.filters.is_empty();

    if opts.list {
        for (_, name) in &matched {
            println!("{name}");
        }
        if filtered_out > 0 || has_filters {
            println!(
                "{} test(s) listed ({} filtered out, {} total)",
                matched.len(),
                filtered_out,
                all_tests.len()
            );
        } else {
            println!("{} test(s) listed", matched.len());
        }
        return 0;
    }

    match verify_program(&prog, crate::cache_dir_for(opts.file, false).as_deref()) {
        Ok(r) => {
            let mono_cov_diags = flint_proof::verify_compiled_generic_coverage(&prog, &r, &checked.fn_origins);
            if !mono_cov_diags.is_empty() {
                emit_diags_with_map(&mono_cov_diags, &source_map, opts.file, &src, opts.diag_fmt);
                return 1;
            }
            if !r.warnings.is_empty() && opts.diag_fmt != ErrorFormat::LegacyJsonArray {
                emit_diags_with_map(&r.warnings, &source_map, opts.file, &src, opts.diag_fmt);
            }
        }
        Err(ds) => {
            emit_diags_with_map(&ds, &source_map, opts.file, &src, opts.diag_fmt);
            return 1;
        }
    }

    if all_tests.is_empty() {
        println!("0 tests found in {}", opts.file);
        return 0;
    }

    if matched.is_empty() {
        println!(
            "OK: 0 test(s) passed; 0 failed; {filtered_out} filtered out on {}",
            opts.target
        );
        return 0;
    }

    let selected_indices: Vec<usize> = matched.iter().map(|(idx, _)| *idx).collect();
    let ssa = match lower_to_ssa_with_selected_tests_for_target(
        &prog,
        &checked,
        1,
        tcfg,
        Some(&selected_indices),
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SSA lowering error: {e}");
            return 1;
        }
    };

    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);

    if opts.target == "wasm32" {
        let wasm_art = match compile_wasm(&ssa) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("wasm32 codegen error: {e}");
                return 1;
            }
        };
        let wasm_p = tmp.join(format!("flint_test_runner_{pid}_{seq}.wasm"));
        let js_p = tmp.join(format!("flint_test_runner_{pid}_{seq}.mjs"));
        if let Err(e) = std::fs::write(&wasm_p, &wasm_art.wasm) {
            eprintln!("error writing temp wasm `{}`: {e}", wasm_p.display());
            return 1;
        }
        let js = format!(
            "import fs from 'node:fs';\n\
             const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\n\
             const arg = process.argv[2];\n\
             if (arg !== undefined) {{\n\
               const n = instance.exports.__flint_run_test(BigInt(arg));\n\
               console.log(n.toString());\n\
             }} else {{\n\
               const n = instance.exports.main();\n\
               console.log(n.toString());\n\
             }}\n",
            wasm_p.to_str().unwrap()
        );
        if let Err(e) = std::fs::write(&js_p, js) {
            let _ = std::fs::remove_file(&wasm_p);
            eprintln!("error writing temp runner `{}`: {e}", js_p.display());
            return 1;
        }
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let outcomes = execute_tests_with_jobs(ssa.test_names.len(), opts.jobs, |idx| {
            let mut cmd = Command::new("node");
            cmd.arg(&js_p).arg(idx.to_string());
            run_single_command(cmd)
        });
        let run_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let _ = std::fs::remove_file(&wasm_p);
        let _ = std::fs::remove_file(&js_p);
        return report_outcomes(
            &RunMeta {
                target: "wasm32",
                filtered_out,
                has_filters,
                jobs: opts.jobs,
                compile_ms,
                run_ms,
            },
            &ssa.test_names,
            &outcomes,
        );
    }

    if opts.target == "x86_64-linux" || opts.target == "arm64-linux" {
        let arm = opts.target == "arm64-linux";
        let made = if arm {
            compile_ssa_arm64_linux(&ssa, false).map(|a| a.binary)
        } else {
            compile_ssa_x86_64(&ssa).map(|a| a.binary)
        };
        let binary = match made {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{} codegen error: {e}", opts.target);
                return 1;
            }
        };
        let work_dir = tmp.join(format!("flint_test_linux_{pid}_{seq}"));
        if let Err(e) = std::fs::create_dir_all(&work_dir) {
            eprintln!("error creating temp dir `{}`: {e}", work_dir.display());
            return 1;
        }
        let bin_p = work_dir.join("flint_test_runner");
        if let Err(e) = std::fs::write(&bin_p, &binary) {
            let _ = std::fs::remove_dir_all(&work_dir);
            eprintln!("error writing temp binary `{}`: {e}", bin_p.display());
            return 1;
        }
        if let Err(e) = std::fs::set_permissions(&bin_p, std::fs::Permissions::from_mode(0o755)) {
            let _ = std::fs::remove_dir_all(&work_dir);
            eprintln!("error setting +x on `{}`: {e}", bin_p.display());
            return 1;
        }
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let outcomes = execute_tests_with_jobs(ssa.test_names.len(), opts.jobs, |idx| {
            let idx_str = idx.to_string();
            let mut cmd = if cfg!(target_os = "linux") && arm == cfg!(target_arch = "aarch64") {
                let mut c = Command::new(&bin_p);
                c.arg(&idx_str);
                c
            } else {
                let mut c = Command::new("docker");
                c.args([
                    "run",
                    "--rm",
                    "--platform",
                    if arm { "linux/arm64" } else { "linux/amd64" },
                    "-v",
                    &format!("{}:/work:ro", work_dir.display()),
                    "debian:bookworm-slim",
                    "/work/flint_test_runner",
                    &idx_str,
                ]);
                c
            };
            let _ = &mut cmd;
            run_single_command(cmd)
        });
        let run_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let _ = std::fs::remove_dir_all(&work_dir);
        return report_outcomes(
            &RunMeta {
                target: opts.target,
                filtered_out,
                has_filters,
                jobs: opts.jobs,
                compile_ms,
                run_ms,
            },
            &ssa.test_names,
            &outcomes,
        );
    }

    if opts.target == "x86_64-windows" {
        let binary = match compile_ssa_x86_64_windows(&ssa, Subsystem::Console) {
            Ok(a) => a.binary,
            Err(e) => {
                eprintln!("x86_64-windows codegen error: {e}");
                return 1;
            }
        };
        let work_dir = tmp.join(format!("flint_test_windows_{pid}_{seq}"));
        let made = std::fs::create_dir_all(&work_dir)
            .and_then(|()| std::fs::write(work_dir.join("test.exe"), &binary));
        if let Err(e) = made {
            let _ = std::fs::remove_dir_all(&work_dir);
            eprintln!("error writing the test program in `{}`: {e}", work_dir.display());
            return 1;
        }
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let outcomes = crate::windows_run::run_tests(&work_dir, ssa.test_names.len(), opts.jobs);
        let run_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let _ = std::fs::remove_dir_all(&work_dir);
        let outcomes = match outcomes {
            Ok(o) => o,
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        };
        return report_outcomes(
            &RunMeta {
                target: opts.target,
                filtered_out,
                has_filters,
                jobs: opts.jobs,
                compile_ms,
                run_ms,
            },
            &ssa.test_names,
            &outcomes,
        );
    }

    let art = match compile_ssa_arm64(&ssa, "flint_test") {
        Ok(a) => a,
        Err(e) => {
            eprintln!("arm64 codegen error: {e}");
            return 1;
        }
    };
    let bin_p = tmp.join(format!("flint_test_runner_bin_{pid}_{seq}"));
    if let Err(e) = std::fs::write(&bin_p, &art.binary) {
        eprintln!("error writing temp binary `{}`: {e}", bin_p.display());
        return 1;
    }
    if let Err(e) = std::fs::set_permissions(&bin_p, std::fs::Permissions::from_mode(0o755)) {
        let _ = std::fs::remove_file(&bin_p);
        eprintln!("error setting +x on `{}`: {e}", bin_p.display());
        return 1;
    }
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let outcomes = execute_tests_with_jobs(ssa.test_names.len(), opts.jobs, |idx| {
        let mut cmd = Command::new(&bin_p);
        cmd.arg(idx.to_string());
        run_single_command(cmd)
    });
    let run_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let _ = std::fs::remove_file(&bin_p);

    report_outcomes(
        &RunMeta {
            target: "arm64",
            filtered_out,
            has_filters,
            jobs: opts.jobs,
            compile_ms,
            run_ms,
        },
        &ssa.test_names,
        &outcomes,
    )
}
