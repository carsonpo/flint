//! Direct WebAssembly 1.0 + SIMD128 binary emitter and JS/Worker glue generator.
//! Zero external crates, zero wasm-ld, zero LLVM.

pub mod enc;
pub mod glue;

pub use enc::{
    compile_wasm, compile_wasm_with_abi, compile_wasm_with_options, WasmAbiSig, WasmAbiTy,
    WasmArtifact, WasmOptOptions,
};
pub use glue::{generate_dts, generate_mjs};
