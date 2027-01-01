//! Direct x86-64 + SIMD instruction encoder, Linux ELF64 and Windows PE32+ executable emitters,
//! and general SSA / HTTP+SSE / libcuda lowering.
//! Zero external crates, zero gcc, zero ld.

pub mod elf;
pub mod enc;
pub mod http_cuda;
pub mod pe;
pub mod ssa_lower;
mod win_libs;

pub use elf::{Elf64Builder, ElfError};
pub use enc::{Cc, Label, X64Asm};
pub use ssa_lower::{
    compile_ssa_x86_64, compile_ssa_x86_64_object, compile_ssa_x86_64_so, compile_ssa_x86_64_windows,
    X64Artifact, X64FnCodegenReport, X64ObjectArtifact, X64SoArtifact,
};
