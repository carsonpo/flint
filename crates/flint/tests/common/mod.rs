//! Settings that depend on the computer that runs the tests.
#![allow(dead_code)]

/// An x86-64 Linux computer that `ssh` can reach without a password. The tests also run their
/// x86-64 programs there. Set it when you build the tests:
///
/// `FLINT_X86_HOST=my-server cargo test --release`
///
/// If it is not set, the tests make the x86-64 programs but do not run them.
pub const X86_HOST: &str = match option_env!("FLINT_X86_HOST") {
    Some(host) => host,
    None => "",
};
