//! Lexer, AST, recursive-descent parser, and multi-file/package loader for Flint.

pub mod ast;
pub mod fmt;
pub mod intlit;
pub mod lexer;
pub mod loader;
pub mod parser;
pub mod requires_exec;

pub use ast::*;
pub use intlit::{IntJoin, join_int_names, is_negative_untyped_int, is_untyped_int_expr, untyped_int_tail_range, untyped_int_value};
pub use requires_exec::{
    expr_is_executable_requires, expr_is_executable_requires_with_128, is_128_int_type,
    is_executable_requires_builtin, is_executable_requires_builtin_method,
    is_executable_requires_cast_target,
};
pub use loader::{
    attrs_match_cfg, compute_module_interface_hash, filter_cfg_program, fingerprint_file_list,
    load_program, load_program_with_fingerprint, load_program_with_map, load_program_with_meta,
    load_program_with_options, load_program_with_overlay, load_program_with_overlay_map,
    load_single_module_with_prefixes, load_single_module_with_prefixes_and_map, LoadError,
    LoadedFile, LoadedModuleMeta, LoadedProgram, LoadedWorkspace,
};
pub use parser::{parse, parse_with_offset};
