//! Direct WebAssembly 1.0 + SIMD128 binary emitter and JS/Worker glue generator.
//! Zero external crates, zero wasm-ld, zero LLVM.

mod data;
pub mod enc;
pub mod glue;
mod opt;

pub use enc::{
    compile_wasm, compile_wasm_with_abi, compile_wasm_with_options, WasmAbiSig, WasmAbiTy,
    WasmArtifact, WasmOptOptions, DEFAULT_STACK_SIZE, STACK_SIZES,
};
pub use glue::{generate_dts, generate_mjs};
