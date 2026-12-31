mod call_checks;
mod callgraph;
mod callgraph_env;
mod exports;

pub(super) use call_checks::{reject_nested_or_unsupported_calls, reject_shadowed_callee_calls};
pub use callgraph::{
    CallGraphAnalysis, verify_callgraph_and_termination, verify_no_verified_recursion,
};
pub use exports::{is_executable_requires, verify_unverified_callers_and_exports};
