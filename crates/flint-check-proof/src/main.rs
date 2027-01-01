//! Standalone zero-dependency proof-trace checker for Flint (`flint-check-proof`).
//!
//! Trusts ONLY this crate + the Rust standard library (zero crate dependencies, zero `unsafe`).
//! Re-checks every Farkas combination (exact arbitrary-precision `BigInt`), Chvátal-Gomory
//! GCD cut, equality divisibility contradiction, finite integer split, `forall` instantiation,
//! Skolem freshness, and theory axiom in a JSON proof trace emitted by `flint explain --proof`.

#![forbid(unsafe_code)]

mod axioms;
mod bigint;
mod bv_rup;
mod check;
mod json;
mod lia;
mod logic;
mod source;

pub(crate) use bigint::BigInt;
pub(crate) use check::VerifiedVc;
pub(crate) use json::Json;
pub(crate) use lia::check_le;
pub(crate) use logic::{
    Atom, BinOp, CmpOp, Formula, LinExpr, Term, lin_to_term, parse_term, simp_f, term_to_lin,
};

use std::time::Instant;

/// `0.1.0`, and the commit if the build gives one in `FLINT_COMMIT`.
fn version() -> String {
    match option_env!("FLINT_COMMIT") {
        Some(c) if !c.is_empty() => format!("{} ({c})", env!("CARGO_PKG_VERSION")),
        _ => env!("CARGO_PKG_VERSION").to_string(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut trace_path, mut source_path, mut allow_unbound_fn, mut strict_termination, mut allow_sorry): (
        Option<String>,
        Option<String>,
        bool,
        bool,
        bool,
    ) = (None, None, false, false, false);
    let mut ai = 0;
    while ai < args.len() {
        let a = &args[ai];
        if a == "--help" || a == "-h" {
            eprintln!("usage: flint-check-proof <trace.json> [--source <file.fl>] [--allow-unbound-fn] [--strict-termination] [--allow-sorry]");
            std::process::exit(0);
        } else if a == "--version" || a == "-V" {
            println!("flint-check-proof {}", version());
            std::process::exit(0);
        } else if a == "--source" {
            ai += 1;
            if ai >= args.len() { eprintln!("missing path after --source"); std::process::exit(2); }
            source_path = Some(args[ai].clone());
        } else if let Some(p) = a.strip_prefix("--source=") {
            source_path = Some(p.to_string());
        } else if a == "--allow-unbound-fn" {
            allow_unbound_fn = true;
        } else if a == "--strict-termination" {
            strict_termination = true;
        } else if a == "--allow-sorry" {
            allow_sorry = true;
        } else if trace_path.is_none() {
            trace_path = Some(a.clone());
        } else {
            eprintln!("unexpected argument `{a}`\nusage: flint-check-proof <trace.json> [--source <file.fl>] [--allow-unbound-fn] [--strict-termination] [--allow-sorry]");
            std::process::exit(2);
        }
        ai += 1;
    }
    let Some(trace_file) = trace_path else {
        eprintln!("usage: flint-check-proof <trace.json> [--source <file.fl>] [--allow-unbound-fn] [--strict-termination] [--allow-sorry]");
        std::process::exit(2);
    };
    if strict_termination && source_path.is_none() {
        eprintln!("FAIL: --strict-termination requires --source <file.fl>");
        std::process::exit(2);
    }
    if allow_sorry && source_path.is_none() {
        eprintln!("FAIL: --allow-sorry requires --source <file.fl>");
        std::process::exit(2);
    }
    let t0 = Instant::now();
    let raw = std::fs::read_to_string(&trace_file).unwrap_or_else(|e| { eprintln!("flint-check-proof: `{trace_file}`: {e}"); std::process::exit(1); });
    let (verified, total_br, trace_sha256) = match check::check_bundle(&raw, allow_sorry) {
        Ok(r) => r,
        Err(e) => { eprintln!("FAIL: {e}"); std::process::exit(1); }
    };
    let bound_report = if let Some(ref sp) = source_path {
        let src = std::fs::read_to_string(sp).unwrap_or_else(|e| { eprintln!("flint-check-proof: `{sp}`: {e}"); std::process::exit(1); });
        let actual_sha = check::sha256_hex(src.as_bytes());
        if let Some(ref expected_sha) = trace_sha256 {
            if expected_sha != &actual_sha {
                eprintln!("FAIL: source-binding FAIL: source SHA-256 mismatch (trace={expected_sha}, file={actual_sha})");
                std::process::exit(1);
            }
        }
        match source::verify_against_source_file(
            std::path::Path::new(sp),
            &src,
            &verified,
            allow_unbound_fn,
            strict_termination,
            allow_sorry,
        ) {
            Ok(rep) => {
                if !rep.unbound_fns.is_empty() && trace_sha256.is_none() {
                    eprintln!("FAIL: source-binding FAIL: unbound fn trace missing `source_sha256`");
                    std::process::exit(1);
                }
                for w in &rep.warnings {
                    eprintln!("{w}");
                }
                Some(rep)
            }
            Err(e) => { eprintln!("FAIL: {e}"); std::process::exit(1); }
        }
    } else { None };

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    check::print_report(&verified, total_br, ms, source_path.as_deref(), bound_report.as_ref());
}
