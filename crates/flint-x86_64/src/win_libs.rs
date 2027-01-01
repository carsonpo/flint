//! Which DLL each import of a Windows program comes from. A PE file names the DLL of every symbol,
//! so there is no search: a function that is not in the C library needs `@link(lib = "...")`.

use flint_ir::{SsaImport, SsaLink, SsaLinkKind};

/// The C library that is part of Windows since version 10.
pub const CRT: &str = "ucrtbase.dll";

/// C functions that `ucrtbase.dll` exports under their usual names, sorted.
const CRT_FUNCTIONS: &[&str] = &[
    "__p___argc", "__p___wargv", "_configure_wide_argv", "_ecvt", "_errno", "_exit", "_fcvt", "_getpid", "_isatty", "_stricmp", "_strnicmp", "_time64",
    "_wcsicmp", "abort", "abs", "acos", "acosf", "acosh", "asin", "asinf", "asinh", "atan",
    "atan2", "atan2f", "atanf", "atanh", "atof", "atoi", "atol", "atoll", "bsearch", "calloc",
    "cbrt", "cbrtf", "ceil", "ceilf", "clock", "copysign", "copysignf", "cos", "cosf", "cosh",
    "coshf", "erf", "erfc", "exit", "exp", "exp2", "exp2f", "expf", "expm1", "fabs", "fclose",
    "fdim", "feof", "ferror", "fflush", "fgetc", "fgets", "floor", "floorf", "fma", "fmaf",
    "fmax", "fmaxf", "fmin", "fminf", "fmod", "fmodf", "fopen", "fputc", "fputs", "fread",
    "free", "frexp", "fseek", "ftell", "fwrite", "getenv", "hypot", "hypotf", "isalnum",
    "isalpha", "isdigit", "isspace", "labs", "ldexp", "lgamma", "llabs", "llround", "log",
    "log10", "log10f", "log1p", "log2", "log2f", "logb", "logf", "lrint", "lround", "malloc",
    "memchr", "memcmp", "memcpy", "memmove", "memset", "modf", "nearbyint", "nextafter", "pow",
    "powf", "putc", "putchar", "puts", "qsort", "raise", "rand", "realloc", "remainder",
    "remove", "rename", "rint", "rintf", "round", "roundf", "scalbn", "setvbuf", "signal", "sin",
    "sinf", "sinh", "sinhf", "sqrt", "sqrtf", "srand", "strcat", "strchr", "strcmp", "strcpy",
    "strcspn", "strerror", "strlen", "strncat", "strncmp", "strncpy", "strpbrk", "strrchr",
    "strspn", "strstr", "strtod", "strtof", "strtok", "strtol", "strtoll", "strtoul", "strtoull",
    "system", "tan", "tanf", "tanh", "tanhf", "tgamma", "tolower", "toupper", "trunc", "truncf",
    "ungetc", "wcscmp", "wcslen",
];

/// The file name of a library that `@link(lib = "...")` names.
fn dll_name(lib: &str) -> String {
    match lib {
        "c" | "libc" | "m" | "libm" | "pthread" | "libpthread" | "dl" | "libdl" => CRT.to_string(),
        _ if lib.to_ascii_lowercase().ends_with(".dll") || lib.ends_with(".drv") => lib.to_string(),
        _ => format!("{lib}.dll"),
    }
}

/// The name of an import in the assembler: `dll!symbol`. The DLL is the one that `@link` names for
/// this function; or the C library; or the only library that the program links at all. If there is
/// none, it is `?`, and `missing_dlls` reports the function if the program uses it.
pub fn import_key(imp: &SsaImport, links: &[SsaLink]) -> String {
    let sym = &imp.import_name;
    if sym.starts_with("__flint_win_") || matches!(sym.as_str(), "dlopen" | "dlsym" | "dlclose") {
        return sym.clone(); // `win_runtime` has these
    }
    if let Some(lib) = &imp.link_lib {
        return format!("{}!{sym}", dll_name(lib));
    }
    if CRT_FUNCTIONS.binary_search(&sym.as_str()).is_ok() {
        return format!("{CRT}!{sym}");
    }
    let mut libs = links.iter().filter(|l| l.kind == SsaLinkKind::Lib).map(|l| dll_name(&l.name));
    match (libs.next(), libs.next()) {
        (Some(dll), None) => format!("{dll}!{sym}"),
        _ => format!("?!{sym}"),
    }
}

/// Split the keys into `(dll, symbol)`, or say which functions have no DLL.
pub fn split_imports(keys: &[String]) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::with_capacity(keys.len());
    let mut missing: Vec<&str> = Vec::new();
    for k in keys {
        match k.split_once('!') {
            Some(("?", sym)) => missing.push(sym),
            Some((dll, sym)) => out.push((dll.to_string(), sym.to_string())),
            None => missing.push(k),
        }
    }
    if missing.is_empty() {
        return Ok(out);
    }
    missing.sort_unstable();
    let list: Vec<String> = missing.iter().map(|s| format!("`{s}`")).collect();
    Err(format!(
        "{} not in the C library of Windows: write `@link(lib = \"...\")` before the `extern fn` to name its DLL, or exclude it with `@cfg(\"!windows\")`",
        if let [one] = list.as_slice() {
            format!("{one} is")
        } else {
            format!("{} are", list.join(", "))
        }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flint_ir::SsaTy;

    fn key(sym: &str, lib: Option<&str>, links: &[&str]) -> String {
        let imp = SsaImport {
            name: "f".to_string(),
            module: "env".to_string(),
            import_name: sym.to_string(),
            link_lib: lib.map(str::to_string),
            params: Vec::new(),
            ret: SsaTy::Void,
            effects: Vec::new(),
        };
        let links: Vec<SsaLink> = links
            .iter()
            .map(|l| SsaLink { kind: SsaLinkKind::Lib, name: l.to_string() })
            .collect();
        import_key(&imp, &links)
    }

    #[test]
    fn every_import_has_one_dll() {
        assert!(CRT_FUNCTIONS.windows(2).all(|w| w[0] < w[1]), "the table must be sorted");
        assert_eq!(key("malloc", None, &["a", "b"]), "ucrtbase.dll!malloc");
        assert_eq!(key("Sleep", Some("kernel32"), &["a"]), "kernel32.dll!Sleep");
        assert_eq!(key("free", Some("My.DLL"), &[]), "My.DLL!free");
        assert_eq!(key("sqlite3_open", None, &["sqlite3"]), "sqlite3.dll!sqlite3_open");
        assert_eq!(key("sqlite3_open", None, &["sqlite3", "z"]), "?!sqlite3_open");
        let keys = ["?!fork".to_string(), "a.dll!b".to_string(), "?!execvp".to_string()];
        let e = split_imports(&keys).unwrap_err();
        assert!(e.starts_with("`execvp`, `fork` are not in the C library"), "{e}");
        assert_eq!(split_imports(&keys[1..2]).unwrap(), [("a.dll".to_string(), "b".to_string())]);
    }
}
