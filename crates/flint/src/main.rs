//! Flint CLI: check, build, fmt, explain, bench, lsp.

mod bench;
mod build;
mod c_header;
mod explain;
mod fmt_cmd;
mod inc_build;
mod js_emit;
mod lsp;
mod profile;
mod py_emit;
mod test_runner;

use bench::*;
use build::*;
use explain::*;
use profile::*;

use flint_arm64::{
    compile_ssa_arm64, compile_ssa_arm64_dylib, compile_ssa_arm64_object,
    compile_ssa_arm64_with_asm, compile_ssa_arm64_with_reloc,
};
use flint_check::{check, check_for_target};
use flint_core::{
    build_bsd_archive, build_sysv_archive, explain_code, should_use_color, Diag, Sha256, SimdWidth,
    SourceMap, TargetConfig,
};
use flint_ir::lower_to_ssa_for_target;
use flint_proof::verify_program;
use flint_syntax::{
    fingerprint_file_list, load_program_with_map,
};
use flint_wasm::{compile_wasm, compile_wasm_with_options, WasmOptOptions};
use flint_x86_64::{compile_ssa_x86_64, compile_ssa_x86_64_object, compile_ssa_x86_64_so};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "help" || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }

    let rc = match args[0].as_str() {
        "check" => cmd_check(&args[1..]),
        "test" => cmd_test(&args[1..]),
        "build" => cmd_build(&args[1..]),
        "explain" => cmd_explain(&args[1..]),
        "check-proof" => cmd_check_proof(&args[1..]),
        "profile" => cmd_profile(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "bench-bounds" => cmd_bench_bounds(&args[1..]),
        "fmt" => fmt_cmd::cmd_fmt(&args[1..]),
        "lsp" => lsp::cmd_lsp(&args[1..]),
        other => {
            eprintln!("unknown command `{other}`");
            print_usage();
            1
        }
    };
    process::exit(rc);
}

fn cmd_check_proof(args: &[String]) -> i32 {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let bin = exe_dir
        .map(|d| d.join("flint-check-proof"))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from("flint-check-proof"));
    match Command::new(&bin).args(args).status() {
        Ok(st) => st.code().unwrap_or(1),
        Err(e) => {
            eprintln!(
                "failed to invoke standalone checker `{}`: {e} (build with `cargo build --release --bin flint-check-proof`)",
                bin.display()
            );
            1
        }
    }
}

fn print_usage() {
    eprintln!(
        "flint — direct-to-native & wasm32 verified systems language (ARM64 Mach-O, x86-64 Linux ELF64, WASM32 SIMD128)\n\
         \n\
         Commands:\n\
         \tflint check <file> [--cfg <name>]... [--strict-termination] [--error-format=human|json] [--json] [--no-cache]\n\
         \tflint test <file> [--filter|-f <substr>]... [--list] [--jobs|-j <N>] [--target arm64|x86_64-linux|wasm32] [--simd sse2|avx2|avx512|auto] [--cfg <name>]... [--error-format=human|json]\n\
         \tflint build <file> [--target arm64|x86_64-linux|wasm32] [--simd sse2|avx2|avx512|auto] [--cfg <name>]... [--strict-termination] [--emit exe|obj|staticlib|cdylib|py|header|js] [--no-glue] [-o <out>] [-O0|-O1] [--timings] [--no-cache] [--error-format=human|json]\n\
         \tflint profile <file> [--duration <sec>] [--folded] [-- <args...>]   (flamegraph + hot lines + spills + bounds)\n\
         \tflint explain --perf [--target arm64|x86_64-linux] <file> [fn]   (frame, per-loop cost/pressure/hazards, spills, bounds)\n\
         \tflint explain --bounds <file> [fn]   (every runtime-guarded bounds check with line & source)\n\
         \tflint explain --api [topic]          (built-in ref: ops|buf|slice|simd|bounds|perf|all)\n\
         \tflint explain --assumptions <file>   (3-way static/runtime/unsafe audit)\n\
         \tflint explain --asm [--target arm64|x86_64-linux] [--fn <name>] <file> | --proof [--strict-termination] [--emit-proof-trace <path>] <file> | <FNNN>\n\
         \tflint check-proof <trace.json>   (invoke standalone zero-dep proof-trace checker)\n\
         \tflint bench <file> [--size-mb N] [--threads T]\n\
         \tflint bench-bounds <examples_dir>\n\
         \tflint fmt [--check] [--diff] [--stdin] [path...]   (canonical 2-space code formatter)\n\
         \tflint lsp   (start Language Server Protocol server over stdio)"
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ErrorFormat {
    Human,
    Json,
    LegacyJsonArray,
}

pub(crate) fn parse_error_format(val: &str) -> Result<ErrorFormat, String> {
    match val {
        "human" => Ok(ErrorFormat::Human),
        "json" => Ok(ErrorFormat::Json),
        other => Err(format!(
            "unsupported --error-format `{other}` (expected `human` or `json`)"
        )),
    }
}

pub(crate) fn emit_diags(diags: &[Diag], file: &str, src: &str, fmt: ErrorFormat) {
    match fmt {
        ErrorFormat::Json => {
            for d in diags {
                eprintln!("{}", d.render_json(file, src));
            }
        }
        ErrorFormat::LegacyJsonArray => {
            let items: Vec<String> = diags.iter().map(|d| d.render_json(file, src)).collect();
            println!("[{}]", items.join(","));
        }
        ErrorFormat::Human => {
            let color = should_use_color();
            for d in diags {
                eprint!("{}", d.render_pretty(file, src, color));
            }
        }
    }
}

pub(crate) fn emit_diags_with_map(
    diags: &[Diag],
    map: &SourceMap,
    fallback_file: &str,
    fallback_src: &str,
    fmt: ErrorFormat,
) {
    if map.is_empty() {
        emit_diags(diags, fallback_file, fallback_src, fmt);
        return;
    }
    match fmt {
        ErrorFormat::Json => {
            for d in diags {
                eprintln!("{}", d.render_json_with_map(map));
            }
        }
        ErrorFormat::LegacyJsonArray => {
            let items: Vec<String> = diags.iter().map(|d| d.render_json_with_map(map)).collect();
            println!("[{}]", items.join(","));
        }
        ErrorFormat::Human => {
            let color = should_use_color();
            for d in diags {
                eprint!("{}", d.render_pretty_with_map(map, color));
            }
        }
    }
}

const BUILD_CACHE_TAG: &str = flint_core::COMPILER_FINGERPRINT;

fn cache_dir_for(file: &str, no_cache: bool) -> Option<PathBuf> {
    if no_cache {
        return None;
    }
    let parent = Path::new(file).parent().unwrap_or_else(|| Path::new("."));
    Some(parent.join(".flint").join("proof_cache"))
}

fn build_cache_dir_for(file: &str, no_cache: bool) -> Option<PathBuf> {
    if no_cache {
        return None;
    }
    let parent = Path::new(file).parent().unwrap_or_else(|| Path::new("."));
    Some(parent.join(".flint").join("build_cache"))
}

fn depfile_path(bcache: &Path, file: &str) -> PathBuf {
    let canon = std::fs::canonicalize(file).unwrap_or_else(|_| PathBuf::from(file));
    let key = Sha256::hex(
        format!("{BUILD_CACHE_TAG}:deps:{}", canon.to_string_lossy()).as_bytes(),
    );
    bcache.join(format!("deps_{}.txt", &key[..16]))
}

fn try_fast_source_fp(bcache: &Path, file: &str) -> Option<String> {
    let txt = std::fs::read_to_string(depfile_path(bcache, file)).ok()?;
    let paths: Vec<PathBuf> = txt
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(PathBuf::from)
        .collect();
    if paths.is_empty() {
        return None;
    }
    fingerprint_file_list(&paths)
}

fn save_depfile(bcache: &Path, file: &str, paths: &[PathBuf]) {
    let _ = std::fs::create_dir_all(bcache);
    let body: String = paths
        .iter()
        .map(|p| format!("{}\n", p.to_string_lossy()))
        .collect();
    let _ = std::fs::write(depfile_path(bcache, file), body);
}

