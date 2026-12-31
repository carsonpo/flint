#![forbid(unsafe_code)]
//! Integer semantics: the type checker, the code generator and both proof tools must agree.
//!
//! Proofs use exact integers. Compiled code uses machine types, converts silently between them and
//! wraps. Each test here failed before the shared rules (`binary_int_ty`, `common_int_ty`, exact
//! literals, conversion obligations): ordinary code read out of bounds, or a proof "proved" a
//! result that the program does not give.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn flint(args: &[&str]) -> (bool, String) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().to_path_buf();
    let o = Command::new(env!("CARGO_BIN_EXE_flint")).current_dir(root).args(args).output().unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    (o.status.success(), text)
}

fn tmp(src: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("flint_int_sem_{}_{id}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join("t.fl");
    std::fs::write(&p, src).unwrap();
    p
}

fn checks(src: &str) -> Result<(), String> {
    let p = tmp(src);
    let (ok, text) = flint(&["check", "--no-cache", p.to_str().unwrap()]);
    let _ = std::fs::remove_dir_all(p.parent().unwrap());
    if ok { Ok(()) } else { Err(text) }
}

/// Build and run a program; return the numbers that it prints before `main`'s own result.
fn run(src: &str) -> Vec<u64> {
    let p = tmp(src);
    let bin = p.with_extension("bin");
    let (ok, text) =
        flint(&["build", "--no-cache", "-o", bin.to_str().unwrap(), p.to_str().unwrap()]);
    assert!(ok, "build failed: {text}\n{src}");
    let o = Command::new(&bin).output().unwrap();
    let _ = std::fs::remove_dir_all(p.parent().unwrap());
    assert!(o.status.success(), "run failed: {:?}\n{src}", o.status);
    let mut v: Vec<u64> =
        String::from_utf8_lossy(&o.stdout).split_whitespace().map(|x| x.parse().unwrap()).collect();
    v.pop();
    v
}

/// Prove with `flint` and, if that passes, check the trace with `flint-check-proof --source`.
fn proves(src: &str) -> bool {
    let p = tmp(src);
    let tr = p.with_extension("json");
    let (ok, _) = flint(&[
        "explain", "--proof", "--emit-proof-trace", tr.to_str().unwrap(), p.to_str().unwrap(),
    ]);
    if ok {
        let mut cp = PathBuf::from(env!("CARGO_BIN_EXE_flint"));
        cp.set_file_name("flint-check-proof");
        let o = Command::new(cp)
            .args([tr.to_str().unwrap(), "--source", p.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            o.status.success(),
            "the strict checker refused a proof that `flint` accepted:\n{}\n{src}",
            String::from_utf8_lossy(&o.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(p.parent().unwrap());
    ok
}

/// Each body indexes `t: [16]u64` or `xs`; none may compile, because each can leave its bounds.
#[test]
fn ordinary_code_cannot_read_out_of_bounds() {
    let refused = [
        ("negative let", "fn f(xs: Slice<u64>) -> u64 { let b = -1; if xs.len > 0 { return xs[b] } 0 }"),
        ("i64 minus one", "fn f(xs: Slice<u64>, i: i64) -> u64 { if i <= 1 && xs.len > 2 { return xs[i - 1] } 0 }"),
        ("signed remainder", "fn f(xs: Slice<u64>, i: i64) -> u64 { if xs.len > 0 { return xs[i % xs.len] } 0 }"),
        ("u32 wrap", "fn f(xs: Slice<u64>, i: u32) -> u64 { if i + 1 < xs.len { return xs[i] } 0 }"),
        (
            "wide load after u32 wrap",
            "fn f(b: Slice<u8>, a: u32, c: u32) -> u32 { if a + c + 4 <= b.len { return b.load_u32_le(a + c) } 0 }",
        ),
        (
            "endless loop",
            "fn f() -> u64 { let t: [16]u64 = [1; 16]; let mut i: usize = 0; let mut s: u64 = 0; while true { s = s + t[i]; i = i + 1 } s }",
        ),
        ("array of another width", "fn f(a: [2]u8) -> u64 { let b: [2]u64 = a; b[1] }"),
        (
            "inout of another width",
            "fn g(inout x: u32) { x = 70000 }\nfn f() -> u64 { let t: [256]u64 = [1; 256]; let mut a: u8 = 1; g(inout a); t[a] }",
        ),
        (
            "literal arm too large",
            "fn f(c: bool, y: u8) -> u64 { let t: [256]u64 = [1; 256]; let z = if c { 300 } else { y }; t[z] }",
        ),
        (
            "wider if arm",
            "fn f(c: bool, y: u8, a: u32) -> u64 { let t: [256]u64 = [1; 256]; let z = if c { y } else { a }; t[z] }",
        ),
        (
            "wider match arm",
            "fn f(y: u8, a: u32) -> u64 { let t: [256]u64 = [1; 256]; let z = match a { 0 => y, _ => a }; t[z] }",
        ),
        (
            "wider select arm",
            "fn f(y: u8, a: u32) -> u64 { let t: [256]u64 = [1; 256]; let z = select(a < 1, y, a); t[z] }",
        ),
        (
            "wider max operand",
            "fn f(y: u8, a: u32) -> u64 { let t: [256]u64 = [1; 256]; let z = max(y, a); t[z] }",
        ),
    ];
    let accepted: Vec<&str> = refused
        .iter()
        .filter(|(_, src)| checks(&format!("{src}\nfn main() -> i32 {{ 0 }}\n")).is_ok())
        .map(|(n, _)| *n)
        .collect();
    assert!(accepted.is_empty(), "unsafe programs were accepted: {accepted:?}");
}

#[test]
fn safe_forms_of_the_same_code_are_accepted() {
    for src in [
        "fn f(xs: Slice<u64>, i: usize) -> u64 { if i >= 1 && i <= 2 && xs.len > 2 { return xs[i - 1] } 0 }",
        "fn f(xs: Slice<u64>, i: usize) -> u64 { if xs.len > 0 { return xs[i % xs.len] } 0 }",
        "fn f(xs: Slice<u64>) -> u64 { let mut s: u64 = 0; let mut i: usize = 0; while i < xs.len { s = s + xs[i]; i = i + 1 } s }",
        "fn f(b: Slice<u8>, a: u32) -> u32 { let u = a as usize; let mut k: usize = 0; let mut s: u32 = 0; while u + k + 4 <= b.len { s = s + b.load_u32_le(u + k); k = k + 4 } s }",
        "fn f(y: u8, a: u32) -> u64 { let t: [256]u64 = [1; 256]; let z: u8 = max(y, a); t[z] }",
        "fn f() -> i64 { let t = [-1, 5, -7]; t[2] }",
    ] {
        let r = checks(&format!("{src}\nfn main() -> i32 {{ 0 }}\n"));
        assert!(r.is_ok(), "refused a safe program:\n{src}\n{}", r.unwrap_err());
    }
}

/// The end of a scan loop, `xs[0..i]`: `i` is `<= xs.len` only if the loop condition and each step keep it.
#[test]
fn slice_to_a_loop_counter_needs_a_reason() {
    let f = |body: &str| {
        checks(&format!(
            "fn f(xs: Slice<u8>, ys: Slice<u8>) -> usize {{\n let mut i: usize = 0\n {body}\n let q = xs[0..i]\n q.len\n}}\nfn main() -> i32 {{ 0 }}\n"
        ))
    };
    for ok in [
        "while i < xs.len { i = i + 1 }",
        "while i < xs.len && xs[i] != 32 { i = i + 1 }",
        "let n = xs.len\n while i < n { i = i + 1 }",
        "while i < xs.len { if xs[i] == 32 { break }\n i = i + 1 }",
        "while i + 4 <= xs.len { i = i + 4 }",
    ] {
        f(ok).unwrap_or_else(|e| panic!("safe loop refused: {ok}\n{e}"));
    }
    for bad in [
        "while i < 1000 { i = i + 1 }",
        "while i < ys.len { i = i + 1 }",
        "while i < xs.len { i = i + 2 }",
        "while i < xs.len { i = i + 1\n i = i + 1 }",
        "while i < xs.len { i = i + 1 }\n i = i + 1",
        "while i < xs.len || i < 1000 { i = i + 1 }",
    ] {
        assert!(f(bad).is_err(), "unsafe loop accepted: {bad}");
    }
}

#[test]
fn slice_range_with_start_after_end_traps() {
    let p = tmp(
        "fn f(xs: Slice<u8>, a: usize, b: usize) -> usize { if a <= xs.len && b <= xs.len { let s = xs[a..b]; return s.len } 0 }\nfn main() -> i32 with { Fs } { let s: Slice<u8> = \"abcdef\"; Fs.print_u64(f(s, 5, 2) as u64); 0 }\n",
    );
    let bin = p.with_extension("bin");
    let (ok, text) =
        flint(&["build", "--no-cache", "-o", bin.to_str().unwrap(), p.to_str().unwrap()]);
    if ok {
        let o = Command::new(&bin).output().unwrap();
        assert!(!o.status.success(), "`xs[5..2]` gave a slice: {}", String::from_utf8_lossy(&o.stdout));
    } else {
        assert!(text.contains("error["), "{text}");
    }
    let _ = std::fs::remove_dir_all(p.parent().unwrap());
}

/// Untyped literals and comparisons between types have their mathematical value.
/// `n * 8` wraps to 16 bytes, but the length stays 2^61 + 2: each index below it passes its check.
#[test]
fn impossible_buffer_size_stops_the_program() {
    for (ctor, change) in [("zeros(n)", ""), ("with_cap(n)", "b.push(1)"), ("new()", "b.resize(n, 0)")] {
        let src = format!(
            "fn mk(n: usize) -> u64 with {{ Alloc }} {{\n let mut b = Buf<u64>::{ctor}\n {change}\n let r = b.len as u64\n b.free()\n r\n}}\nfn main() -> i32 with {{ Alloc }} {{ if mk(2305843009213693954) == 0 {{ 1 }} else {{ 0 }} }}\n"
        );
        let p = tmp(&src);
        let bin = p.with_extension("bin");
        let (ok, text) = flint(&["build", "--no-cache", "-o", bin.to_str().unwrap(), p.to_str().unwrap()]);
        assert!(ok, "build failed: {text}");
        let status = Command::new(&bin).output().unwrap().status;
        let _ = std::fs::remove_dir_all(p.parent().unwrap());
        assert!(!status.success(), "`{ctor}` {change} continued with an impossible size");
    }
}

#[test]
fn literals_and_mixed_comparisons_are_exact() {
    let src = r#"
const NEG: i64 = 3 - 10
const TAB: [3]i64 = [0 - 1, 2 - 5, 4]
fn b(x: bool) -> u64 { if x { 1 } else { 0 } }
fn cmp(a: i64, c: u64) -> u64 { b(a < c) + 2 * b(a > c) + 4 * b(a == c) }
fn lit(x: u8) -> u64 { b(x < 300) + 2 * b(x > -1) }
fn main() -> i32 with { Fs } {
  Fs.print_u64(b(-1 < 5))
  Fs.print_u64(b(NEG < 0))
  Fs.print_u64((0 - TAB[1]) as u64)
  Fs.print_u64((0 - (3 - 10) / 2) as u64)
  Fs.print_u64(cmp(-1, 5))
  Fs.print_u64(cmp(-1, 18446744073709551615))
  Fs.print_u64(cmp(7, 7))
  Fs.print_u64(lit(44))
  0
}
"#;
    assert_eq!(run(src), [1, 1, 3, 3, 1, 1, 4, 3]);
}

/// A generic argument gets the type in which the compiled code computes the value.
#[test]
fn generic_inference_uses_the_wider_operand() {
    let src = "fn id<T>(x: T) -> T { x }\nfn main() -> i32 with { Fs } { let a: u8 = 200; let c: u32 = 70000; Fs.print_u64(id(a + c) as u64); Fs.print_u64(id(if c > 1 { c } else { a }) as u64); 0 }\n";
    assert_eq!(run(src), [70200, 70000]);
}

/// Every place where a value converts to a narrower type needs a proof that it fits.
#[test]
fn a_proof_cannot_ignore_a_narrowing_conversion() {
    let sites = [
        ("let", "", "u8", "let z: u8 = a; z"),
        ("assignment", "", "u8", "let mut z: u8 = 0; z = a; z"),
        ("tail", "", "u8", "a"),
        ("return", "", "u8", "return a"),
        ("inferred let", "", "u8", "let z = a; z"),
        ("argument", "fn g(q: u8) -> u8 ensures result == q { q } proof { omega }", "u8", "let z = g(a); z"),
        ("call result", "fn g(q: u32) -> u32 ensures result == q { q } proof { omega }", "u8", "g(a)"),
        ("call result let", "fn g(q: u32) -> u32 ensures result == q { q } proof { omega }", "u32", "let z: u8 = g(a); z"),
        ("field", "struct P { v: u8 }", "u8", "let p = P { v: a }; p.v"),
        ("payload", "", "u8", "let o: Option<u8> = Option::Some(a); match o { Option::Some(x) => x, Option::None => 0 }"),
        ("if arm", "", "u8", "if a > 1 { a } else { 0 }"),
        ("match arm", "", "u8", "match a { 0 => 1, _ => a }"),
        ("min", "", "u8", "min(a, 100000)"),
        ("mixed add", "", "u8", "let one: i8 = 1; a + one - 1"),
    ];
    let mut wrong = Vec::new();
    let mut lost = Vec::new();
    for (name, pre, ret, body) in sites {
        let src = |lim: &str| {
            format!("{pre}\nfn f(a: u32) -> {ret}\n  requires {lim}\n  ensures result == a\n{{ {body} }} proof {{ omega }}\n")
        };
        if proves(&src("a == 300")) {
            wrong.push(name);
        }
        if !proves(&src("a >= 2 && a <= 100")) {
            lost.push(name);
        }
    }
    assert!(wrong.is_empty(), "proved that a `u8` holds 300: {wrong:?}");
    assert!(lost.is_empty(), "no longer proves a value that fits: {lost:?}");
}

#[test]
fn a_proof_cannot_ignore_a_narrowing_store() {
    for (name, src) in [
        ("index", "fn f(inout b: Buf<u8>, a: u32) -> u64\n  requires b.len > 0 && a == 300\n  ensures b[0] == 300\n{ b[0] = a; 0 } proof { omega }\n"),
        ("pop", "fn f(inout b: Buf<u32>) -> u64\n  requires b.len == 1 && b[0] == 300\n  ensures result == 300\n{ let x: u8 = b.pop(); x as u64 } proof { omega }\n"),
        ("field", "struct P { v: u8 }\nfn f(inout s: P, a: u32) -> u64\n  requires a == 300\n  ensures s.v == 300\n{ s.v = a; 0 } proof { omega }\n"),
        ("byte literal", "fn f() -> u32\n  ensures result == 297\n{ let x = b'a' + 200; x } proof { omega }\n"),
    ] {
        assert!(!proves(src), "{name}: proved a value that does not fit");
    }
}

/// Run each `x <op> y` for each pair of types, then ask for a proof that the result is NOT what
/// the program printed. Every such proof is wrong, so none may pass.
#[test]
fn no_proof_contradicts_a_mixed_operation() {
    let tys: [(&str, i128, i128); 6] = [
        ("u8", 0, u8::MAX as i128),
        ("i8", i8::MIN as i128, i8::MAX as i128),
        ("u32", 0, u32::MAX as i128),
        ("i32", i32::MIN as i128, i32::MAX as i128),
        ("u64", 0, u64::MAX as i128),
        ("i64", i64::MIN as i128, i64::MAX as i128),
    ];
    let lit = |v: i128| match v {
        v if v == i64::MIN as i128 => "(0 - 9223372036854775807 - 1)".to_string(),
        v if v < 0 => format!("(0 - {})", -v),
        v => v.to_string(),
    };
    let mut cases = Vec::new();
    let mut k = 0usize;
    for (a, alo, ahi) in tys {
        for (b, blo, bhi) in tys {
            for op in ["+", "-", "*", "/", "%", "&", "^", "<", "=="] {
                // One of a few edge values for each operand, chosen in a fixed order.
                k += 1;
                let x = [ahi, 7.min(ahi), alo.max(-7), ahi / 2 + 3][k % 4];
                let y = [2, blo.max(-3), bhi, 5][(k / 4) % 4];
                if y == 0 && matches!(op, "/" | "%") {
                    continue;
                }
                cases.push((a, b, op, x, y));
            }
        }
    }
    let mut src = String::new();
    let mut calls = String::new();
    for (i, (a, b, op, x, y)) in cases.iter().enumerate() {
        let e = match *op {
            "<" | "==" => format!("if x {op} y {{ 1 }} else {{ 0 }}"),
            "/" | "%" => format!("if y != 0 {{ ((x {op} y) as i64) as u64 }} else {{ 0 }}"),
            _ => format!("((x {op} y) as i64) as u64"),
        };
        src += &format!("fn f{i}(x: {a}, y: {b}) -> u64 {{ {e} }}\n");
        calls += &format!("  Fs.print_u64(f{i}({}, {}))\n", lit(*x), lit(*y));
    }
    let out = run(&format!("{src}fn main() -> i32 with {{ Fs }} {{\n{calls}  0\n}}\n"));
    assert_eq!(out.len(), cases.len());

    let wrong = |i: usize| {
        let (a, b, op, x, y) = cases[i];
        let body = match op {
            "<" | "==" => format!("if x {op} y {{ 1 }} else {{ 0 }}"),
            _ => format!("(x {op} y) as i64"),
        };
        proves(&format!(
            "fn f(x: {a}, y: {b}) -> i64\n  requires x == {} && y == {}\n  ensures result != {}\n{{ {body} }} proof {{ omega }}\n",
            lit(x),
            lit(y),
            lit(out[i] as i64 as i128)
        ))
    };
    let next = AtomicUsize::new(0);
    let bad: Vec<String> = std::thread::scope(|s| {
        let work = || {
            let mut bad = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= cases.len() {
                    return bad;
                }
                if wrong(i) {
                    bad.push(format!("{:?} gives {}", cases[i], out[i] as i64));
                }
            }
        };
        let hs: Vec<_> = (0..4).map(|_| s.spawn(work)).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    assert!(bad.is_empty(), "{} wrong proofs: {bad:#?}", bad.len());
}

/// Deep constant expressions must not take exponential time in either proof tool.
#[test]
fn deep_constant_expression_is_fast() {
    let sum = vec!["1"; 50].join(" + ");
    let t = std::time::Instant::now();
    assert!(proves(&format!(
        "const N: u64 = {sum}\nfn f() -> u64\n  ensures result == 50\n{{ N }} proof {{ omega }}\n"
    )));
    assert!(t.elapsed().as_secs() < 20, "took {:?}", t.elapsed());
}
