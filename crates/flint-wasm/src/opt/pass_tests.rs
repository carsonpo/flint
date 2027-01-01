//! One small function for each thing a pass does, and for each mistake one has made.

use super::bits::Known;
use super::ir::*;
use super::module::Program;
use super::{clean, fold, lift, live, narrow, peephole, reuse, sink, words};
use Ty::{I32, I64};

/// Names the operator where it has one that says more than its number.
fn name(op: &Op) -> String {
    match *op {
        Op::I32(v) => v.to_string(),
        Op::I64(v) => format!("{v}L"),
        Op::Get(l) => format!("${l}"),
        Op::Set(l) => format!("${l} ="),
        Op::Tee(l) => format!("${l} :="),
        Op::Load { off, .. } => format!("load+{off}"),
        Op::Store { off, .. } => format!("store+{off}"),
        Op::Num(n) => match n {
            opc::I32_EQZ | opc::I64_EQZ => "!".into(),
            opc::I64_NE => "!=".into(),
            opc::I32_ADD | opc::I64_ADD => "+".into(),
            opc::I32_MUL | opc::I64_MUL => "*".into(),
            opc::I32_AND | opc::I64_AND => "&".into(),
            opc::I64_DIV_U => "/".into(),
            opc::I64_REM_U => "%".into(),
            opc::WRAP => "wrap".into(),
            opc::EXTEND_U => "extend".into(),
            _ => format!("op{n:x}"),
        },
        Op::Call(f) => format!("call{f}"),
        Op::Br(l) => format!("br{l}"),
        Op::BrIf(l) => format!("br_if{l}"),
        Op::Block(_) => "do".into(),
        Op::Loop(_) => "loop".into(),
        ref op => format!("{op:?}").to_lowercase(),
    }
}

fn show(e: &Expr) -> String {
    if e.args.is_empty() {
        return name(&e.op);
    }
    let args: Vec<String> = e.args.iter().map(show).collect();
    format!("({} {})", name(&e.op), args.join(" "))
}

fn get(l: u32) -> Expr {
    Expr::get(l, I64)
}

fn get32(l: u32) -> Expr {
    Expr::get(l, I32)
}

fn add(a: Expr, b: Expr) -> Expr {
    Expr::num(if a.ty == I32 { opc::I32_ADD } else { opc::I64_ADD }, vec![a, b])
}

fn wrap(a: Expr) -> Expr {
    Expr::num(opc::WRAP, vec![a])
}

fn load(a: Expr) -> Expr {
    Expr::new(Op::Load { op: opc::I64_LOAD, align: 3, off: 0 }, I64, vec![a])
}

fn store(a: Expr, v: Expr) -> Expr {
    Expr::new(Op::Store { op: opc::I64_STORE, align: 3, off: 0 }, Ty::None, vec![a, v])
}

fn call(f: u32, args: Vec<Expr>) -> Expr {
    Expr::new(Op::Call(f), Ty::None, args)
}

fn block(l: Label, list: Vec<Expr>) -> Expr {
    Expr::block(l, Ty::None, list)
}

fn when(c: Expr, arm: Label, list: Vec<Expr>) -> Expr {
    Expr::new(Op::If, Ty::None, vec![c, block(arm, list)])
}

/// A function with `params` and, after them, `locals`; labels up to 20 are free to use.
fn func(params: &[Ty], locals: &[Ty], result: Ty, list: Vec<Expr>) -> Func {
    let body = Expr::block(FUNCTION, result, list);
    Func { params: params.to_vec(), result, locals: [params, locals].concat(), body, next_label: 20 }
}

fn after(mut f: Func, pass: impl Fn(&mut Func)) -> String {
    pass(&mut f);
    check(&f, "the pass");
    show(&f.body)
}

fn known(functions: usize) -> Known {
    Known { results: vec![64; functions], params: Vec::new() }
}

#[test]
fn sink_puts_a_value_where_it_is_read() {
    let f = func(&[I64], &[I64, I64], I64, vec![
        Expr::set(1, load(wrap(get(0)))),
        Expr::set(2, add(get(1), Expr::i64(1))),
        add(get(2), get(2)),
    ]);
    assert_eq!(after(f, sink::sink), "(do nop nop (+ ($2 := (+ (load+0 (wrap $0)) 1L)) $2))");
}

#[test]
fn sink_keeps_a_load_before_a_store() {
    let f = func(&[I32], &[I64], I64, vec![
        Expr::set(1, load(get32(0))),
        store(get32(0), Expr::i64(5)),
        get(1),
    ]);
    assert_eq!(after(f, sink::sink), "(do ($1 = (load+0 $0)) (store+0 $0 5L) $1)");
}

#[test]
fn sink_keeps_the_order_of_traps() {
    let div = |op, l| Expr::num(op, vec![Expr::i64(9), get(l)]);
    let f = func(&[I64, I64], &[I64, I64], I64, vec![
        Expr::set(2, div(opc::I64_DIV_U, 0)),
        Expr::set(3, div(opc::I64_REM_U, 1)),
        add(get(3), get(2)),
    ]);
    assert_eq!(after(f, sink::sink), "(do ($2 = (/ 9L $0)) nop (+ (% 9L $1) $2))");
}

#[test]
fn sink_takes_no_branch_out_of_its_block() {
    // The value of $1 leaves block 2. It stays inside, though it is read after the block.
    let value = Expr::new(Op::If, I64, vec![
        get32(0),
        Expr::block(3, Ty::Never, vec![Expr::br(2)]),
        Expr::block(4, I64, vec![Expr::i64(7)]),
    ]);
    let f = func(&[I32], &[I64], I64, vec![block(2, vec![Expr::set(1, value)]), get(1)]);
    assert_eq!(after(f, sink::sink), "(do (do ($1 = (if $0 (do br2) (do 7L)))) $1)");
}

#[test]
fn offsets_are_folded_where_nothing_wraps() {
    let peephole = |f: &mut Func| peephole::peephole(f, 0, &known(1));
    let at = |a: Expr| func(&[I64, I32], &[], I64, vec![load(a)]);
    let plus = |n| wrap(add(get(0), Expr::i64(n)));
    assert_eq!(after(at(plus(8)), peephole), "(do (load+8 (wrap $0)))");
    assert_eq!(after(at(plus(1023)), peephole), "(do (load+1023 (wrap $0)))");
    // $0 may be 2^32 - 1024.
    assert_eq!(after(at(plus(1024)), peephole), "(do (load+0 (+ (wrap $0) 1024)))");
    assert_eq!(after(at(plus(-8)), peephole), "(do (load+0 (+ (wrap $0) -8)))");
    // This one is less than 2^16.
    let small = Expr::num(opc::I32_AND, vec![get32(1), Expr::i32(0xFFFF)]);
    assert_eq!(after(at(add(small, Expr::i32(5000))), peephole), "(do (load+5000 (& $1 65535)))");
}

#[test]
fn the_opposite_of_not_x_is_not_x_itself() {
    // (x == 0) ^ 1 is 1 for every other x.
    let value = |x: Expr| {
        let zero = Expr::num(opc::I32_EQZ, vec![x]);
        let f = func(&[I32], &[], I32, vec![Expr::num(opc::I32_XOR, vec![zero, Expr::i32(1)])]);
        after(f, |f| peephole::peephole(f, 0, &known(1)))
    };
    assert_eq!(value(get32(0)), "(do (! (! $0)))");
    assert_eq!(value(Expr::num(opc::I32_AND, vec![get32(0), Expr::i32(1)])), "(do (& $0 1))");
}

#[test]
fn clean_leaves_a_branch_to_the_end_of_its_own_arm() {
    let f = func(&[I32], &[], Ty::None, vec![
        when(get32(0), 1, vec![Expr::br(1), Expr::br(FUNCTION)]),
        call(0, vec![]),
    ]);
    assert_eq!(after(f.clone(), clean::clean), "(do (if $0 (do br1)) call0)");
    let twice = |f: &mut Func| {
        clean::clean(f);
        clean::clean(f);
    };
    assert_eq!(after(f, twice), "(do call0)");
}

#[test]
fn lift_gives_an_if_its_value() {
    let f = func(&[I32], &[I64], I64, vec![
        Expr::new(Op::If, Ty::None, vec![
            get32(0),
            block(1, vec![Expr::set(1, Expr::i64(5))]),
            block(2, vec![Expr::set(1, Expr::i64(6))]),
        ]),
        get(1),
    ]);
    assert_eq!(after(f, lift::lift), "(do ($1 = (if $0 (do 5L) (do 6L))) $1)");
}

#[test]
fn checks_share_one_trap() {
    let check = |l: u32, arm| when(get32(l), arm, vec![Expr::unreachable()]);
    let f = func(&[I32, I32, I32], &[], Ty::None, vec![check(0, 1), check(1, 2), check(2, 3)]);
    assert_eq!(after(f, fold::fold_tails), "(do (do (br_if20 $0) (br_if20 $1) (br_if20 $2) br0) unreachable)");
}

#[test]
fn a_write_nobody_reads_goes_and_its_trap_stays() {
    let value = Expr::num(opc::I64_DIV_U, vec![Expr::i64(1), get(0)]);
    let f = func(&[I64], &[I64, I64], Ty::None, vec![Expr::set(1, value), Expr::set(2, load(wrap(get(0))))]);
    let pass = |f: &mut Func| {
        live::remove_dead_writes(f);
        clean::clean(f);
    };
    assert_eq!(after(f, pass), "(do (drop (/ 1L $0)))");
}

#[test]
fn reuse_computes_once_until_memory_changes() {
    let value = || add(load(add(get32(0), Expr::i32(8))), Expr::i64(1000));
    let f = func(&[I32], &[], Ty::None, vec![
        call(0, vec![value()]),
        store(get32(0), add(value(), value())),
    ]);
    // The call may write to memory; the two after it are the same.
    assert_eq!(
        after(f, reuse::reuse),
        "(do (call0 (+ (load+0 ($1 := (+ $0 8))) 1000L)) \
         (store+0 $0 (+ ($2 := (+ (load+0 $1) 1000L)) $2)))"
    );
}

#[test]
fn a_local_is_narrowed_only_if_its_high_half_is_not_missed() {
    let byte = || Expr::new(Op::Load { op: opc::I64_LOAD8_U, align: 0, off: 0 }, I64, vec![get32(0)]);
    let pass = |f: &mut Func| narrow::narrow_locals(f, 0, &known(1));
    let low = vec![Expr::set(1, byte()), store(wrap(get(1)), Expr::i64(0)), store(wrap(get(1)), Expr::i64(1))];
    let mut f = func(&[I32], &[I64], Ty::None, low);
    pass(&mut f);
    assert_eq!(f.locals, [I32, I32]);
    // $1 has 64 bits, and the comparisons see all of them.
    let differs = || Expr::num(opc::I64_NE, vec![get(1), Expr::num(opc::EXTEND_U, vec![get32(0)])]);
    let mut f = func(&[I32], &[I64], Ty::None, vec![
        Expr::set(1, load(get32(0))),
        when(differs(), 1, vec![call(0, vec![])]),
        when(differs(), 2, vec![call(0, vec![])]),
    ]);
    pass(&mut f);
    assert_eq!(f.locals, [I32, I64]);
}

fn program(funcs: Vec<Func>, exported: &[usize]) -> Program {
    let exported = (0..funcs.len()).map(|i| exported.contains(&i)).collect();
    Program { imports: Vec::new(), funcs, exported }
}

#[test]
fn a_parameter_that_gets_a_large_value_inside_stays_wide() {
    let callee = |inside: i64| {
        func(&[I64], &[], Ty::None, vec![
            store(wrap(get(0)), Expr::i64(1)),
            store(wrap(get(0)), Expr::i64(2)),
            Expr::set(0, Expr::i64(inside)),
            store(Expr::i32(2048), get(0)),
        ])
    };
    for (inside, ty) in [(7, I32), (1 << 40, I64)] {
        let extended = || Expr::num(opc::EXTEND_U, vec![get32(0)]);
        let caller = func(&[I32], &[], Ty::None, vec![call(1, vec![extended()]), call(1, vec![extended()])]);
        let mut p = program(vec![caller, callee(inside)], &[0]);
        let known = narrow::learn(&p.funcs, 0, &p.exported, &known(2));
        narrow::narrow_signatures(&mut p.funcs, 0, &p.exported, &known);
        assert_eq!(p.funcs[1].params, [ty], "with {inside}");
    }
}

#[test]
fn parameters_nobody_reads_or_that_are_constant_go() {
    let callee = func(&[I64, I64, I64], &[], Ty::None, vec![store(wrap(get(1)), get(2))]);
    let pass = |n| call(1, vec![get(0), Expr::i64(4096), Expr::i64(n)]);
    let caller = func(&[I64], &[], Ty::None, vec![pass(1), pass(2)]);
    let mut p = program(vec![caller, callee], &[0]);
    p.remove_unused_parameters();
    assert_eq!(show(&p.funcs[0].body), "(do (call1 1L) (call1 2L))");
    assert_eq!(p.funcs[1].params, [I64]);
    assert_eq!(show(&p.funcs[1].body), "(do (store+0 (wrap 4096L) $0))");
}

#[test]
fn a_function_with_one_caller_goes_into_it() {
    let callee = func(&[I64], &[I64], Ty::None, vec![Expr::set(1, get(0)), store(wrap(get(1)), get(0))]);
    let caller = func(&[I64], &[], Ty::None, vec![call(1, vec![get(0)])]);
    let mut p = program(vec![caller, callee], &[0]);
    assert!(p.inline());
    let index = p.arrange();
    assert_eq!((p.funcs.len(), index[0]), (1, 0));
    // (Its own local begins as 0 again.)
    assert_eq!(show(&p.funcs[0].body), "(do (do ($1 = $0) ($2 = 0L) (do ($2 = $1) (store+0 (wrap $2) $1))))");
}

#[test]
fn equal_functions_become_one() {
    let leaf = || func(&[I64], &[], Ty::None, vec![store(wrap(get(0)), get(0))]);
    // These two are the same as soon as 2 and 3 are.
    let user = |f| func(&[I64], &[], Ty::None, vec![call(f, vec![get(0)])]);
    let mut p = program(vec![user(2), user(3), leaf(), leaf()], &[0, 1]);
    let index = p.arrange();
    assert_eq!(p.funcs.len(), 2);
    assert_eq!(index[0], index[1]);
    assert_eq!(index[2], index[3]);
}

#[test]
fn a_run_of_copied_words_becomes_a_call() {
    let at = |l, n| add(get32(l), Expr::i32(8 * n));
    let copies = |n: i32| (0..n).map(|i| store(at(0, i), load(at(1, i)))).collect::<Vec<_>>();
    let run = |runs: &[i32]| {
        let mut f = func(&[I32, I32], &[], Ty::None, runs.iter().flat_map(|&n| copies(n)).collect());
        peephole::peephole(&mut f, 0, &known(1));
        let mut p = program(vec![f], &[0]);
        words::outline_copies(&mut p);
        (show(&p.funcs[0].body), p.funcs.len())
    };
    assert_eq!(run(&[2]).1, 1);
    // The loop for copies and the one for zeros (`arrange` takes away what is not called).
    assert_eq!(run(&[6]), ("(do (call1 $0 $1 48))".to_string(), 3));
    // A length that comes again has a function of its own.
    assert_eq!(run(&[6, 3, 6]), ("(do (call3 $0 $1) (call1 $0 $1 24) (call3 $0 $1))".to_string(), 4));
}
