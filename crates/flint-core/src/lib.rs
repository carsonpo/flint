//! Core primitives for Flint: spans, structured diagnostics, target config, deterministic SHA-256, and `ar` archives.

pub mod ar;
pub mod diag;
pub mod elf;
pub mod pe;
pub mod sha256;
pub mod span;

pub use ar::{build_bsd_archive, build_sysv_archive};
pub use diag::{
    did_you_mean, explain_code, format_did_you_mean, json_escape, levenshtein, should_use_color,
    Applicability, CodeSuggestion, Diag, DiagLevel, Diagnostic, Fix, Label, LabelStyle,
};
pub use sha256::Sha256;
pub use span::{byte_offset_line_col, SourceFile, SourceMap, Span};

/// Deterministic SHA-256 prefix of all compiler crate sources (computed by `flint-core/build.rs`).
/// Embedded into every build, check, depfile, incremental module, and formal-proof cache key so
/// stale caches never survive a compiler or prover change.
pub const COMPILER_FINGERPRINT: &str = env!("FLINT_COMPILER_FINGERPRINT");

/// Injective separator between a type name and a method/associated-function name in lowered symbols.
/// `$` cannot appear in any Flint identifier, so `{type}$m${method}` can never collide with a user
/// free function (e.g. `F__m`) or another `(type, method)` pair (e.g. `A::b__c` vs `A__b::c`).
pub const METHOD_MANGLE_SEP: &str = "$m$";

/// Injective separator for module-qualified symbols (`alias::item`).
pub const QUAL_MANGLE_SEP: &str = "$q$";

/// Build the injective lowered symbol name for a method or associated function on `type_name`.
pub fn mangle_method_name(type_name: &str, method_name: &str) -> String {
    format!("{type_name}{METHOD_MANGLE_SEP}{method_name}")
}

/// Reserved prefix for compiler-internal lowered helpers (drop glue, hash helpers,
/// test/spawn wrappers, runtime trampolines, etc.).
pub const RESERVED_INTERNAL_PREFIX: &str = "__flint_";

/// Single shared list of all free-function builtin / intrinsic names handled specially
/// by the type checker, monomorphizer, prover, or SSA codegen.
/// User free functions (`fn`, `extern fn`, `spec fn`, `theorem`, `lemma`, generic or not,
/// including imported functions) may NOT use any of these names or the `__flint_` prefix.
/// Methods inside `impl` blocks are unaffected.
pub const BUILTIN_FREE_FN_NAMES: &[&str] = &[
    // Numeric / bit / conditional intrinsics
    "min",
    "max",
    "select",
    "trailing_zeros",
    "leading_zeros",
    "count_ones",
    "wrapping_add",
    "wrapping_sub",
    "wrapping_mul",
    "saturating_add",
    "saturating_sub",
    // Floating-point hardware intrinsics & bitcasts
    "sqrt",
    "abs",
    "floor",
    "ceil",
    "round",
    "trunc",
    "fma",
    "f32_to_bits",
    "f32_from_bits",
    "f64_to_bits",
    "f64_from_bits",
    // Formatting & linear consumption
    "fmt",
    "fmt_ln",
    "consume",
    // Structural generic intrinsics
    "eq",
    "cmp_ord",
    "fast_hash_of",
    "hash_of",
    "sip_hash_of",
    "size_of",
    // Raw memory & pointer intrinsics
    "__mem_alloc",
    "__mem_free",
    "__mem_load_u8",
    "__mem_load_u32",
    "__mem_load_u64",
    "__mem_store_u8",
    "__mem_store_u32",
    "__mem_store_u64",
    "__slice_from_raw",
    "__array_from_raw",
    "__slice_ptr",
    "__str_ptr",
    // Prelude constructors & contract/diagnostic builtins
    "Some",
    "None",
    "Ok",
    "Err",
    "old",
    "assert",
    "assert_eq",
    "print",
    "println",
    "panic",
    "sizeof",
    "alignof",
    "load_u16_le",
    "load_u32_le",
    "load_u64_le",
    "store_u16_le",
    "store_u32_le",
    "store_u64_le",
];

/// Returns `true` if `name` (or its unqualified leaf after `$q$`) is a reserved
/// compiler builtin free-function name or starts with `__flint_`.
pub fn is_reserved_builtin_fn_name(name: &str) -> bool {
    let leaf = name
        .rsplit_once(QUAL_MANGLE_SEP)
        .map(|(_, b)| b)
        .unwrap_or(name);
    name.starts_with(RESERVED_INTERNAL_PREFIX)
        || leaf.starts_with(RESERVED_INTERNAL_PREFIX)
        || BUILTIN_FREE_FN_NAMES.contains(&leaf)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetArch {
    Arm64,
    X86_64,
    Wasm32,
}

/// The operating system a native program is made for (`None` for `wasm32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetOs {
    Macos,
    Linux,
    Windows,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdWidth {
    W128,
    W256,
    W512,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TargetConfig {
    pub arch: TargetArch,
    pub os: TargetOs,
    pub simd: SimdWidth,
}

impl Default for TargetConfig {
    fn default() -> Self {
        Self::default_host()
    }
}

/// The name of the target for the computer that the compiler runs on, as `--target` has it.
pub const HOST_TARGET: &str = if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
    "x86_64-windows"
} else if cfg!(target_arch = "x86_64") {
    "x86_64-linux"
} else if cfg!(target_os = "linux") {
    "arm64-linux"
} else {
    "arm64"
};

impl TargetConfig {
    /// The target with the name [`HOST_TARGET`].
    pub fn default_host() -> Self {
        match HOST_TARGET {
            "x86_64-windows" => Self::x86_64_windows(SimdWidth::W128),
            "x86_64-linux" => Self::x86_64(SimdWidth::W128),
            "arm64-linux" => Self::arm64_linux(),
            _ => Self::arm64(),
        }
    }

    /// macOS on Apple silicon.
    pub fn arm64() -> Self {
        Self { arch: TargetArch::Arm64, os: TargetOs::Macos, simd: SimdWidth::W128 }
    }

    pub fn arm64_linux() -> Self {
        Self { arch: TargetArch::Arm64, os: TargetOs::Linux, simd: SimdWidth::W128 }
    }

    pub fn wasm32() -> Self {
        Self { arch: TargetArch::Wasm32, os: TargetOs::None, simd: SimdWidth::W128 }
    }

    /// Linux on x86-64.
    pub fn x86_64(simd: SimdWidth) -> Self {
        Self { arch: TargetArch::X86_64, os: TargetOs::Linux, simd }
    }

    pub fn x86_64_windows(simd: SimdWidth) -> Self {
        Self { arch: TargetArch::X86_64, os: TargetOs::Windows, simd }
    }

    pub fn simd_bits(self) -> usize {
        match self.simd {
            SimdWidth::W128 => 128,
            SimdWidth::W256 => 256,
            SimdWidth::W512 => 512,
        }
    }

    pub fn u8_lanes(self) -> usize {
        self.simd_bits() / 8
    }

    pub fn f32_lanes(self) -> usize {
        self.simd_bits() / 32
    }

    pub fn f64_lanes(self) -> usize {
        self.simd_bits() / 64
    }

    pub fn cache_tag(self) -> &'static str {
        match (self.arch, self.os, self.simd) {
            (TargetArch::Arm64, TargetOs::Linux, _) => "arm64-linux-w128",
            (TargetArch::Arm64, _, _) => "arm64-w128",
            (TargetArch::Wasm32, _, _) => "wasm32-w128",
            (TargetArch::X86_64, TargetOs::Windows, SimdWidth::W128) => "x86_64-windows-w128",
            (TargetArch::X86_64, TargetOs::Windows, SimdWidth::W256) => "x86_64-windows-w256",
            (TargetArch::X86_64, TargetOs::Windows, SimdWidth::W512) => "x86_64-windows-w512",
            (TargetArch::X86_64, _, SimdWidth::W128) => "x86_64-w128",
            (TargetArch::X86_64, _, SimdWidth::W256) => "x86_64-w256",
            (TargetArch::X86_64, _, SimdWidth::W512) => "x86_64-w512",
        }
    }

    /// Return the active `@cfg(...)` flags for this target (its architecture and its operating
    /// system) plus any user-supplied `--cfg` flags.
    pub fn active_cfgs(self, extra_cfgs: &[String]) -> std::collections::BTreeSet<String> {
        let mut set = std::collections::BTreeSet::new();
        set.insert(
            match self.arch {
                TargetArch::Arm64 => "arm64",
                TargetArch::X86_64 => "x86_64",
                TargetArch::Wasm32 => "wasm32",
            }
            .to_string(),
        );
        match self.os {
            TargetOs::Macos => drop(set.insert("macos".to_string())),
            TargetOs::Linux => drop(set.insert("linux".to_string())),
            TargetOs::Windows => drop(set.insert("windows".to_string())),
            TargetOs::None => {}
        }
        for c in extra_cfgs {
            set.insert(c.clone());
        }
        set
    }

    /// Detect the widest supported x86-64 SIMD level on a native Linux x86-64 host
    /// using `/proc/cpuinfo` (pure safe Rust, zero `unsafe`).
    pub fn detect_host_x86_64_simd() -> SimdWidth {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
                for line in info.lines() {
                    if let Some(rest) = line.strip_prefix("flags") {
                        let has = |tok: &str| rest.split_whitespace().any(|w| w == tok);
                        if has("avx512f") && has("avx512bw") && has("avx512vl") {
                            return SimdWidth::W512;
                        }
                        if has("avx2") && has("fma") {
                            return SimdWidth::W256;
                        }
                        break;
                    }
                }
            }
        }
        SimdWidth::W128
    }
}
