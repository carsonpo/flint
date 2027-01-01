//! Random modules must do the same after the optimizer as before it: the same results, traps,
//! memory, globals and calls of an import, in the same order.
//!
//! The bodies have the form the emitter writes: statements that go through locals, 64-bit
//! integers with narrow values, addresses that are wrapped, runs of word copies.
//!
//! `FLINT_FUZZ_SEEDS=<n>` sets how many modules there are, `FLINT_FUZZ_FIRST=<seed>` where to begin.

use super::Module;
use crate::enc::{put_sleb32, put_sleb64, put_uleb};
use std::fmt::Write as _;
use std::process::Command;

const I32: u8 = 0x7F;
const I64: u8 = 0x7E;
const F64: u8 = 0x7C;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 8) % n
    }

    fn of<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len() as u64) as usize]
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    /// A constant that a rule of the optimizer may care about.
    fn constant(&mut self) -> i64 {
        match self.below(6) {
            0 => self.of(&[0, 1, -1, 2, 3, 8, 255, 65535, 0xFFFF_FFFF, 1 << 32, i64::MIN, i64::MAX]),
            1 => 1 << self.below(63),
            2 => (1 << self.below(63)) - 1,
            3 => self.below(u64::MAX) as i64,
            _ => self.below(200) as i64 - 20,
        }
    }
}

type Signature = (Vec<u8>, Vec<u8>);

/// Writes one function. Function 0 is the import `log(i64)`.
struct Gen<'a> {
    rng: &'a mut Rng,
    code: Vec<u8>,
    locals: Vec<u8>,
    /// Locals that only a loop may write: its counter.
    counters: Vec<u32>,
    sigs: &'a [Signature],
    result: Vec<u8>,
    /// For each open frame, whether a branch may go to it (not to the start of a loop).
    frames: Vec<bool>,
    loops: u32,
    calls: u32,
}

impl Gen<'_> {
    fn op(&mut self, op: u8, n: u32) {
        self.code.push(op);
        put_uleb(&mut self.code, n);
    }

    fn local(&mut self, ty: u8) -> u32 {
        let all: Vec<u32> = (0..self.locals.len() as u32).filter(|&l| self.locals[l as usize] == ty).collect();
        self.rng.of(&all)
    }

    fn writable(&mut self, ty: u8) -> u32 {
        loop {
            let l = self.local(ty);
            if !self.counters.contains(&l) {
                return l;
            }
        }
    }

    fn i32_const(&mut self, v: i32) {
        self.code.push(0x41);
        put_sleb32(&mut self.code, v);
    }

    fn i64_const(&mut self, v: i64) {
        self.code.push(0x42);
        put_sleb64(&mut self.code, v);
    }

    /// An address from 1024 to 20,000, and an offset.
    fn address(&mut self, depth: u32) {
        let more = self.rng.below(900) as i64;
        if self.rng.one_in(2) {
            self.expr(I32, depth);
            self.i32_const(0x3FF8);
            self.code.push(0x71);
            self.i32_const(1024 + more as i32);
            self.code.push(0x6A);
        } else {
            self.expr(I64, depth);
            self.i64_const(0x3FF8);
            self.code.push(0x83);
            self.i64_const(1024);
            self.code.push(0x7C);
            self.i64_const(more);
            self.code.extend([0x7C, 0xA7]);
        }
    }

    fn mem_arg(&mut self) {
        let off = if self.rng.one_in(2) { 0 } else { self.rng.below(64) as u32 };
        self.code.push(0);
        put_uleb(&mut self.code, off);
    }

    fn expr(&mut self, ty: u8, depth: u32) {
        if depth == 0 || self.rng.one_in(4) {
            if self.rng.one_in(3) {
                let c = self.rng.constant();
                match ty {
                    I32 => self.i32_const(c as i32),
                    I64 => self.i64_const(c),
                    _ => {
                        self.code.push(0x44);
                        self.code.extend((c as f64).to_le_bytes());
                    }
                }
            } else {
                let l = self.local(ty);
                self.op(0x20, l);
            }
            return;
        }
        let d = depth - 1;
        // `local.tee`, `select` and `if` with a value, for any type
        match self.rng.below(24) {
            0 => {
                self.expr(ty, d);
                let l = self.writable(ty);
                return self.op(0x22, l);
            }
            1 => {
                self.expr(ty, d);
                self.expr(ty, d);
                self.expr(I32, d);
                return self.code.push(0x1B);
            }
            2 => {
                self.expr(I32, d);
                self.code.extend([0x04, ty]);
                self.frames.push(false);
                self.expr(ty, d);
                self.code.push(0x05);
                self.expr(ty, d);
                self.frames.pop();
                return self.code.push(0x0B);
            }
            3 if self.call(Some(ty), d) => return,
            _ => {}
        }
        match ty {
            I32 => match self.rng.below(10) {
                0..=2 => self.binary(I64, d, &[0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A]),
                3 => self.binary(I32, d, &[0x46, 0x47, 0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F]),
                4 => self.binary(F64, d, &[0x61, 0x62, 0x63, 0x64, 0x65, 0x66]),
                5 => self.unary(I64, d, &[0x50, 0xA7]),
                6 => self.unary(I32, d, &[0x45, 0x67, 0x68, 0x69, 0xC0, 0xC1]),
                7 => {
                    self.address(d);
                    let op = self.rng.of(&[0x28, 0x2C, 0x2D, 0x2E, 0x2F]);
                    self.code.push(op);
                    self.mem_arg();
                }
                8 if self.rng.one_in(3) => self.op(0x23, 0),
                _ => self.binary(I32, d, &[0x6A, 0x6B, 0x6C, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78]),
            },
            I64 => match self.rng.below(10) {
                0 | 1 => self.unary(I32, d, &[0xAD, 0xAD, 0xAC]),
                2 => self.unary(I64, d, &[0x79, 0x7A, 0x7B, 0xC2, 0xC3, 0xC4]),
                3 | 4 => {
                    self.address(d);
                    let op = self.rng.of(&[0x29, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35]);
                    self.code.push(op);
                    self.mem_arg();
                }
                5 => {
                    // A division, which traps now and then
                    self.expr(I64, d);
                    if self.rng.one_in(8) {
                        self.expr(I64, d);
                    } else {
                        let c = self.rng.constant();
                        self.i64_const(if c == 0 || c == -1 { 7 } else { c });
                    }
                    let op = self.rng.of(&[0x7F, 0x80, 0x81, 0x82]);
                    self.code.push(op);
                }
                _ => self.binary(I64, d, &[0x7C, 0x7C, 0x7D, 0x7E, 0x83, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A]),
            },
            _ => match self.rng.below(3) {
                0 => self.unary(I64, d, &[0xB9, 0xBA]),
                1 => self.unary(F64, d, &[0x99, 0x9A, 0x9C]),
                _ => self.binary(F64, d, &[0xA0, 0xA1, 0xA2]),
            },
        }
    }

    fn unary(&mut self, of: u8, depth: u32, ops: &[u8]) {
        self.expr(of, depth);
        let op = self.rng.of(ops);
        self.code.push(op);
    }

    fn binary(&mut self, of: u8, depth: u32, ops: &[u8]) {
        self.expr(of, depth);
        self.unary(of, depth, ops);
    }

    /// A call of a function before this one with this result, if there is one.
    fn call(&mut self, result: Option<u8>, depth: u32) -> bool {
        let limit = if self.loops > 0 { self.sigs.len().min(4) } else { self.sigs.len() };
        let fits: Vec<usize> = (1..limit).filter(|&i| self.sigs[i].1.first().copied() == result).collect();
        if fits.is_empty() || self.calls == 3 {
            return false;
        }
        self.calls += 1;
        let f = self.rng.of(&fits);
        for p in self.sigs[f].0.clone() {
            self.expr(p, depth);
        }
        self.op(0x10, f as u32);
        true
    }

    fn statements(&mut self, depth: u32) {
        for _ in 0..1 + self.rng.below(5) {
            self.statement(depth);
        }
    }

    fn statement(&mut self, depth: u32) {
        match self.rng.below(if depth == 0 { 14 } else { 20 }) {
            0..=6 => {
                let ty = self.rng.of(&[I32, I64, I64, I64, F64]);
                self.expr(ty, 3);
                let l = self.writable(ty);
                self.op(0x21, l);
            }
            7 | 8 => {
                self.address(1);
                let ty = self.rng.of(&[I32, I64]);
                self.expr(ty, 3);
                let op = if ty == I32 { self.rng.of(&[0x36, 0x3A, 0x3B]) } else { self.rng.of(&[0x37, 0x3C, 0x3D, 0x3E]) };
                self.code.push(op);
                self.mem_arg();
            }
            9 => self.words(),
            10 => {
                self.expr(I64, 2);
                self.op(0x10, 0);
            }
            11 => {
                self.expr(I32, 2);
                self.op(0x24, 0);
            }
            12 => {
                if !self.call(None, 2) {
                    self.code.push(0x01);
                }
            }
            13 => {
                // A way out, mostly in an `if`
                let sure = self.rng.one_in(12);
                if !sure {
                    self.expr(I32, 2);
                    self.code.extend([0x04, 0x40]);
                }
                self.frames.push(false);
                let open: Vec<u32> = (0..self.frames.len() as u32 - 1)
                    .filter(|&i| self.frames[i as usize])
                    .collect();
                if !open.is_empty() && !self.rng.one_in(4) {
                    let to = self.rng.of(&open);
                    let depth = self.frames.len() as u32 - 1 - to - u32::from(sure);
                    self.op(0x0C, depth);
                } else if self.rng.one_in(8) {
                    self.code.push(0x00);
                } else {
                    if let Some(&ty) = self.result.first() {
                        self.expr(ty, 2);
                    }
                    self.code.push(0x0F);
                }
                self.frames.pop();
                if !sure {
                    self.code.push(0x0B);
                }
            }
            14..=16 => {
                self.expr(I32, 2);
                self.code.extend([0x04, 0x40]);
                self.frames.push(true);
                self.statements(depth - 1);
                if self.rng.one_in(2) {
                    self.code.push(0x05);
                    self.statements(depth - 1);
                }
                self.frames.pop();
                self.code.push(0x0B);
            }
            17 => {
                self.code.extend([0x02, 0x40]);
                self.frames.push(true);
                self.statements(depth - 1);
                self.expr(I32, 2);
                self.op(0x0D, 0);
                self.statements(depth - 1);
                self.frames.pop();
                self.code.push(0x0B);
            }
            _ => self.counted_loop(depth),
        }
    }

    /// `for i in 0..n`, as the emitter writes it
    fn counted_loop(&mut self, depth: u32) {
        if self.loops == 2 {
            return self.code.push(0x01);
        }
        self.locals.push(I64);
        let i = self.locals.len() as u32 - 1;
        self.counters.push(i);
        self.loops += 1;
        self.i64_const(0);
        self.op(0x21, i);
        self.code.extend([0x02, 0x40, 0x03, 0x40]);
        self.frames.extend([true, false]);
        self.op(0x20, i);
        let n = self.rng.below(5) as i64;
        self.i64_const(n);
        self.code.extend([0x53, 0xAD, 0x50]); // i64.lt_s, extend, eqz
        self.op(0x0D, 1);
        self.code.extend([0x02, 0x40]);
        self.frames.push(true); // `continue`
        self.statements(depth - 1);
        self.frames.pop();
        self.code.push(0x0B);
        self.op(0x20, i);
        self.i64_const(1);
        self.code.push(0x7C);
        self.op(0x21, i);
        self.op(0x0C, 0);
        self.code.extend([0x0B, 0x0B]);
        self.frames.truncate(self.frames.len() - 2);
        self.loops -= 1;
    }

    /// Copies or clears some words. The places may overlap.
    fn words(&mut self) {
        let (to, from) = (self.writable(I32), self.writable(I32));
        self.address(1);
        self.op(0x21, to);
        self.address(1);
        self.op(0x21, from);
        let zeros = self.rng.one_in(3);
        for w in 0..self.rng.below(12) as u32 {
            self.op(0x20, to);
            if zeros {
                self.i64_const(0);
            } else {
                self.op(0x20, from);
                self.code.extend([0x29, 3]);
                put_uleb(&mut self.code, w * 8);
            }
            self.code.extend([0x37, 3]);
            put_uleb(&mut self.code, w * 8);
        }
    }
}

fn function(rng: &mut Rng, sigs: &[Signature], sig: &Signature) -> Vec<u8> {
    let mut locals = sig.0.clone();
    locals.extend([I32, I32, I64, I64, I64, I64, F64, F64]);
    let mut g = Gen {
        rng,
        code: Vec::new(),
        locals,
        counters: Vec::new(),
        sigs,
        result: sig.1.clone(),
        frames: vec![false],
        loops: 0,
        calls: 0,
    };
    g.statements(3);
    if let Some(&ty) = sig.1.first() {
        g.expr(ty, 3);
    }
    g.code.push(0x0B);
    let mut body = Vec::new();
    let own = &g.locals[sig.0.len()..];
    put_uleb(&mut body, own.len() as u32);
    for &ty in own {
        body.extend([1, ty]);
    }
    body.extend(g.code);
    body
}

/// A module with an import, functions, a memory and a global.
struct Parts {
    types: Vec<Signature>,
    functions: Vec<u32>,
    bodies: Vec<Vec<u8>>,
    exports: Vec<u32>,
}

impl Parts {
    fn random(rng: &mut Rng) -> Parts {
        let mut sigs: Vec<Signature> = vec![(vec![I64], vec![])];
        let mut bodies: Vec<Vec<u8>> = Vec::new();
        for _ in 0..10 {
            if sigs.len() > 2 && rng.one_in(10) {
                // The same function again
                sigs.push(sigs.last().unwrap().clone());
                bodies.push(bodies.last().unwrap().clone());
                continue;
            }
            let params = (0..rng.below(5)).map(|_| rng.of(&[I32, I64, I64, F64])).collect();
            let result = (0..rng.below(4).min(1)).map(|_| rng.of(&[I32, I64, I64, F64])).collect();
            let sig = (params, result);
            bodies.push(function(rng, &sigs, &sig));
            sigs.push(sig);
        }
        let last = bodies.len() as u32;
        let exports = (1..=last).filter(|&i| i == last || rng.one_in(2)).collect();
        Parts { functions: (0..sigs.len() as u32).collect(), types: sigs, bodies, exports }
    }

    fn optimized(&self) -> Parts {
        let small = Module {
            types: &self.types,
            functions: self.functions.clone(),
            bodies: self.bodies.clone(),
            exports: self.exports.clone(),
        }
        .optimize()
        .expect("optimize");
        Parts {
            types: small.types,
            functions: small.functions,
            bodies: small.bodies,
            exports: self.exports.iter().map(|&e| small.index[e as usize]).collect(),
        }
    }

    fn wasm(&self) -> Vec<u8> {
        let mut out = b"\0asm\x01\0\0\0".to_vec();
        let mut section = |id: u8, count: usize, items: Vec<u8>| {
            let mut body = Vec::new();
            put_uleb(&mut body, count as u32);
            body.extend(items);
            out.push(id);
            put_uleb(&mut out, body.len() as u32);
            out.extend(body);
        };
        let mut types = Vec::new();
        for (p, r) in &self.types {
            types.push(0x60);
            for side in [p, r] {
                put_uleb(&mut types, side.len() as u32);
                types.extend(side);
            }
        }
        section(1, self.types.len(), types);
        section(2, 1, [&b"\x01e\x01f\x00"[..], &[self.functions[0] as u8]].concat());
        section(3, self.bodies.len(), self.functions[1..].iter().map(|&f| f as u8).collect());
        section(5, 1, vec![0, 1]);
        section(6, 1, vec![I32, 1, 0x41, 5, 0x0B]);
        let mut exports = vec![1, b'm', 2, 0, 1, b'g', 3, 0];
        for (i, &e) in self.exports.iter().enumerate() {
            exports.extend([2, b'f', b'0' + i as u8, 0]);
            put_uleb(&mut exports, e);
        }
        section(7, self.exports.len() + 2, exports);
        let mut code = Vec::new();
        for b in &self.bodies {
            put_uleb(&mut code, b.len() as u32);
            code.extend(b);
        }
        section(10, self.bodies.len(), code);
        out
    }
}

/// Runs each function of both modules, and says where they differ.
const RUNNER: &str = r#"
const fs = require("fs"), dir = process.argv[2], n = +process.argv[3], first = +process.argv[4];
let runs = 0, traps = 0, bad = 0;
const ints = [0n, 1n, -1n, 7n, 255n, 4096n, 0xffffffffn, 0x100000000n, -(1n << 63n), 0x123456789abcdefn];
function load(file) {
  const log = [];
  const wasm = new WebAssembly.Module(fs.readFileSync(`${dir}/${file}`));
  const { exports } = new WebAssembly.Instance(wasm, { e: { f: (v) => { log.push(v); } } });
  return { exports, log, words: new Int32Array(exports.m.buffer) };
}
function run(m, name, args, seed) {
  for (let i = 0, x = seed + 1; i < 8192; i++) m.words[i] = x = (Math.imul(x, 1664525) + 1013904223) | 0;
  m.exports.g.value = 5;
  m.log.length = 0;
  let out;
  try { out = m.exports[name](...args); } catch (e) { out = "trap: " + e.message; traps++; }
  let sum = 0;
  for (let i = 0; i < 8192; i++) sum = (Math.imul(sum, 31) + m.words[i]) | 0;
  return [String(out) + (Object.is(out, -0) ? "-" : ""), sum, m.exports.g.value, m.log.slice(0, 50).join()].join(" | ");
}
for (let i = 0; i < n; i++) {
  const a = load(`${i}.a.wasm`), b = load(`${i}.b.wasm`), sigs = JSON.parse(fs.readFileSync(`${dir}/${i}.json`));
  for (const [name, params] of Object.entries(sigs)) for (let t = 0; t < 6; t++) {
    const args = params.map((p, k) => { const v = ints[(t * 7 + k * 3 + i) % ints.length]; return p == 126 ? v : Number(BigInt.asIntN(32, v)); });
    const x = run(a, name, args, t), y = run(b, name, args, t);
    runs += 1;
    if (x != y && bad++ < 5) console.log(`module ${i} (seed ${first + i}) ${name}(${args})\n  before ${x}\n  after  ${y}`);
  }
}
console.log(`${runs} runs, ${traps / 2} traps, ${bad} different`);
"#;

#[test]
fn random_modules_do_the_same() {
    let modules: usize = std::env::var("FLINT_FUZZ_SEEDS").ok().and_then(|n| n.parse().ok()).unwrap_or(400);
    let seed: u64 = std::env::var("FLINT_FUZZ_FIRST").ok().and_then(|n| n.parse().ok()).unwrap_or(1);
    let dir = std::env::temp_dir().join(format!("flint_wasm_opt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (mut before, mut after) = (0, 0);
    for i in 0..modules {
        let mut rng = Rng((seed + i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let all = Parts::random(&mut rng);
        let a = all.wasm();
        std::fs::write(dir.join(format!("{i}.a.wasm")), &a).unwrap();
        let b = all.optimized().wasm();
        let mut sigs = String::new();
        for (n, &e) in all.exports.iter().enumerate() {
            let sep = if n == 0 { "{" } else { "," };
            write!(sigs, "{sep}\"f{n}\":{:?}", all.types[e as usize].0).unwrap();
        }
        before += a.len();
        after += b.len();
        std::fs::write(dir.join(format!("{i}.b.wasm")), b).unwrap();
        std::fs::write(dir.join(format!("{i}.json")), sigs + "}").unwrap();
    }
    let runner = dir.join("run.cjs");
    std::fs::write(&runner, RUNNER).unwrap();
    let out = Command::new("node").arg(&runner).arg(&dir).arg(modules.to_string()).arg(seed.to_string()).output().expect("run node");
    let text = String::from_utf8_lossy(&out.stdout);
    println!("{before} bytes, then {after}\n{text}");
    assert!(
        out.status.success() && text.ends_with(" 0 different\n"),
        "{text}\n{}\n(the modules are in {})",
        String::from_utf8_lossy(&out.stderr),
        dir.display()
    );
    assert!(after < before);
    let _ = std::fs::remove_dir_all(&dir);
}
