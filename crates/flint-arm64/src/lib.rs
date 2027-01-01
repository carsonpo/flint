//! Direct ARM64 + NEON instruction encoder, IR lowering, and self-signed macOS Mach-O emitter.
//! Zero external crates, zero clang, zero ld, zero codesign.

pub mod elf;
pub mod enc;
pub mod http_cuda;
pub mod inc_link;
pub mod lower;
pub mod macho;
pub mod ssa_lower;

pub use enc::{Asm, Cond, Label};
pub use inc_link::{RelocArm64Fn, RelocArm64Image, RelocExtFixup};
pub use lower::{compile_module, CompiledArtifact, FnCodegenReport};
pub use macho::{MachOBuilder, MachOError};
pub use ssa_lower::{
    compile_ssa_arm64, compile_ssa_arm64_dylib, compile_ssa_arm64_linux, compile_ssa_arm64_object,
    compile_ssa_arm64_prefix_units, compile_ssa_arm64_with_asm, compile_ssa_arm64_with_faults,
    compile_ssa_arm64_with_reloc, Arm64DylibArtifact, Arm64Faults, Arm64ObjectArtifact,
    PrefixArm64Units,
};
