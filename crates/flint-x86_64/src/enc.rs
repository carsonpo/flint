//! Bit-exact x86-64 + SSE2/SSSE3/SSE4.2 + VEX/AVX2/FMA3 + EVEX/AVX-512 instruction encoder
//! with label, rodata, and GOT fixups.

use flint_core::pe::Unwind;

pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R14: u8 = 14;
pub const R15: u8 = 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cc {
    B = 0x2,  // unsigned < (CF=1)
    Ae = 0x3, // unsigned >= (CF=0)
    E = 0x4,  // == (ZF=1)
    Ne = 0x5, // != (ZF=0)
    Be = 0x6, // unsigned <= (CF=1 || ZF=1)
    A = 0x7,  // unsigned > (CF=0 && ZF=0)
    S = 0x8,  // sign (SF=1)
    Ns = 0x9, // not sign (SF=0)
    P = 0xA,  // parity / unordered (PF=1)
    Np = 0xB, // not parity / ordered (PF=0)
    L = 0xC,  // signed <
    Ge = 0xD, // signed >=
    Le = 0xE, // signed <=
    G = 0xF,  // signed >
}

impl Cc {
    pub fn invert(self) -> Self {
        match self {
            Cc::B => Cc::Ae,
            Cc::Ae => Cc::B,
            Cc::E => Cc::Ne,
            Cc::Ne => Cc::E,
            Cc::Be => Cc::A,
            Cc::A => Cc::Be,
            Cc::S => Cc::Ns,
            Cc::Ns => Cc::S,
            Cc::P => Cc::Np,
            Cc::Np => Cc::P,
            Cc::L => Cc::Ge,
            Cc::Ge => Cc::L,
            Cc::Le => Cc::G,
            Cc::G => Cc::Le,
        }
    }
}

pub type FinalizedX64 = (Vec<u8>, Vec<u8>, Vec<String>);
pub type FinalizedX64Object = (Vec<u8>, Vec<u8>, Vec<String>, Vec<X64ObjReloc>);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X64ObjRelocKind {
    /// `R_X86_64_PC32` targeting `.rodata` section symbol with `addend = rodata_off - next_delta`.
    Pc32Rodata { rodata_off: usize, next_delta: i64 },
    /// `R_X86_64_GOTPCREL` targeting undefined global import `import_idx` with `addend = -next_delta`.
    GotPcRelImport { import_idx: usize, next_delta: i64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct X64ObjReloc {
    pub byte_off: u64,
    pub kind: X64ObjRelocKind,
}

#[derive(Debug, Clone)]
enum FixupKind {
    Rel32Label(Label),
    RipRodata(usize),
    RipGot(usize),
}

#[derive(Debug, Clone)]
struct Fixup {
    /// Byte offset of the 4-byte disp32 to patch.
    disp_off: usize,
    /// Byte offset of the next instruction (RIP value).
    next_ip_off: usize,
    kind: FixupKind,
}

pub use flint_core::elf::{import_st_info, FLAG_PREFIX};

#[derive(Debug, Clone)]
pub struct X64Asm {
    /// Code for Windows: C functions are called with the Microsoft x64 convention.
    pub windows: bool,
    /// The prologues of the functions so far, in code order (Windows only).
    pub unwind: Vec<Unwind>,
    pub code: Vec<u8>,
    pub inst_count: usize,
    pub rodata: Vec<u8>,
    pub imports: Vec<String>,
    pub symbols: Vec<(String, Label)>,
    labels: Vec<Option<usize>>,
    label_names: Vec<String>,
    fixups: Vec<Fixup>,
}

impl Default for X64Asm {
    fn default() -> Self {
        Self::new()
    }
}

impl X64Asm {
    pub fn new() -> Self {
        Self {
            windows: false,
            unwind: Vec::new(),
            code: Vec::new(),
            inst_count: 0,
            rodata: Vec::new(),
            imports: Vec::new(),
            symbols: Vec::new(),
            labels: Vec::new(),
            label_names: Vec::new(),
            fixups: Vec::new(),
        }
    }

    pub fn add_symbol(&mut self, name: impl Into<String>, lbl: Label) {
        self.symbols.push((name.into(), lbl));
    }

    pub fn label_count(&self) -> usize {
        self.labels.len()
    }

    /// Create an isolated chunk assembler sharing the `0..global_labels` label namespace
    /// for parallel per-function emission.
    pub fn new_chunk(&self) -> Self {
        Self {
            windows: self.windows,
            unwind: Vec::new(),
            code: Vec::new(),
            inst_count: 0,
            rodata: Vec::new(),
            imports: Vec::new(),
            symbols: Vec::new(),
            labels: vec![None; self.labels.len()],
            label_names: vec![String::new(); self.labels.len()],
            fixups: Vec::new(),
        }
    }

    /// Merge a chunk created by `new_chunk` back into `self` in deterministic order.
    pub fn merge_chunk(&mut self, chunk: X64Asm, global_label_count: usize) {
        let byte_base = self.code.len();
        let local_label_base = self.labels.len();
        self.code.extend_from_slice(&chunk.code);
        self.inst_count += chunk.inst_count;
        self.unwind.extend(chunk.unwind.into_iter().map(|u| Unwind {
            begin: byte_base + u.begin,
            end: byte_base + u.end,
            ops: u.ops,
        }));
        for id in 0..global_label_count {
            if let Some(pos) = chunk.labels[id] {
                self.labels[id] = Some(byte_base + pos);
            }
        }
        for id in global_label_count..chunk.labels.len() {
            self.labels.push(chunk.labels[id].map(|p| byte_base + p));
            let name = chunk
                .label_names
                .get(id)
                .cloned()
                .unwrap_or_else(|| format!(".L{}", self.labels.len() - 1));
            self.label_names.push(name);
        }
        let import_remap: Vec<usize> = chunk
            .imports
            .iter()
            .map(|sym| self.intern_import(sym))
            .collect();
        self.fixups.reserve(chunk.fixups.len());
        for Fixup { disp_off, next_ip_off, kind } in chunk.fixups {
            let mapped = match kind {
                FixupKind::Rel32Label(l) => {
                    let nl = if l.0 < global_label_count {
                        l
                    } else {
                        Label(local_label_base + (l.0 - global_label_count))
                    };
                    FixupKind::Rel32Label(nl)
                }
                FixupKind::RipRodata(off) => FixupKind::RipRodata(off),
                FixupKind::RipGot(idx) => FixupKind::RipGot(import_remap[idx]),
            };
            self.fixups.push(Fixup {
                disp_off: byte_base + disp_off,
                next_ip_off: byte_base + next_ip_off,
                kind: mapped,
            });
        }
    }

    pub fn new_label(&mut self, name: impl Into<String>) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        self.label_names.push(name.into());
        Label(id)
    }

    pub fn bind(&mut self, lbl: Label) {
        self.labels[lbl.0] = Some(self.code.len());
    }

    pub fn label_offset(&self, lbl: Label) -> Option<usize> {
        self.labels[lbl.0]
    }

    /// Whether any code so far refers to `lbl`.
    pub fn is_used(&self, lbl: Label) -> bool {
        self.fixups.iter().any(|f| matches!(f.kind, FixupKind::Rel32Label(l) if l == lbl))
    }

    pub fn add_rodata(&mut self, bytes: &[u8]) -> usize {
        self.add_rodata_aligned(bytes, 8)
    }

    pub fn add_rodata_aligned(&mut self, bytes: &[u8], align: usize) -> usize {
        let a = align.max(1);
        while self.rodata.len() % a != 0 {
            self.rodata.push(0);
        }
        let off = self.rodata.len();
        self.rodata.extend_from_slice(bytes);
        off
    }

    pub fn add_cstr(&mut self, s: &str) -> usize {
        let mut b = s.as_bytes().to_vec();
        b.push(0);
        self.add_rodata(&b)
    }

    pub fn intern_import(&mut self, sym: &str) -> usize {
        if let Some(p) = self.imports.iter().position(|s| s == sym) {
            return p;
        }
        let idx = self.imports.len();
        self.imports.push(sym.to_string());
        idx
    }

    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let mut byte = 0x40u8;
        if w {
            byte |= 0x08;
        }
        if (r & 8) != 0 {
            byte |= 0x04;
        }
        if (x & 8) != 0 {
            byte |= 0x02;
        }
        if (b & 8) != 0 {
            byte |= 0x01;
        }
        if byte != 0x40 {
            self.code.push(byte);
        }
    }

    fn rex_w(&mut self, r: u8, x: u8, b: u8) {
        self.rex(true, r, x, b);
    }

    fn emit_modrm_rr(&mut self, reg: u8, rm: u8) {
        self.code.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    fn emit_modrm_disp32(&mut self, reg: u8, base: u8, disp: i32) {
        // Always use mod=10 (disp32): handles RBP/R13 cleanly and avoids EVEX compressed disp8*N scaling.
        self.code.push(0x80 | ((reg & 7) << 3) | (base & 7));
        if (base & 7) == 4 {
            // RSP/R12 requires SIB byte 0x24 (no index, base=4)
            self.code.push(0x24);
        }
        self.code.extend_from_slice(&disp.to_le_bytes());
    }

    fn emit_sib(&mut self, reg: u8, base: u8, idx: u8, scale_log2: u8) {
        debug_assert!(idx != RSP, "RSP cannot be an x86-64 SIB index register");
        debug_assert!(scale_log2 <= 3);
        if (base & 7) == 5 {
            // RBP/R13 with mod=00 means disp32 with no base, so use mod=01 with disp8=0
            // (disp8=0 scales to 0 under EVEX compressed disp8*N too).
            self.code.push(0x40 | ((reg & 7) << 3) | 4);
            self.code.push((scale_log2 << 6) | ((idx & 7) << 3) | (base & 7));
            self.code.push(0);
        } else {
            self.code.push(((reg & 7) << 3) | 4);
            self.code.push((scale_log2 << 6) | ((idx & 7) << 3) | (base & 7));
        }
    }

    // ---- VEX 3-byte & EVEX 4-byte Prefix Helpers ----

    /// Emit 3-byte VEX prefix (`0xC4 P1 P2`) per Intel SDM Vol. 2A Section 2.3.5.
    /// - `r`, `x`, `b`: high-bit flags (0 or 1, NOT inverted)
    /// - `mmmmm`: `1` = `0F`, `2` = `0F 38`, `3` = `0F 3A`
    /// - `w`: 0 or 1
    /// - `vvvv`: 4-bit register index (0..15; pass 0 when unused -> encoded as `0b1111`)
    /// - `l`: 0 = 128-bit (`xmm`), 1 = 256-bit (`ymm`)
    /// - `pp`: `0` = none, `1` = `66`, `2` = `F3`, `3` = `F2`
    #[allow(clippy::too_many_arguments)]
    pub fn emit_vex3(
        &mut self,
        r: u8,
        x: u8,
        b: u8,
        mmmmm: u8,
        w: u8,
        vvvv: u8,
        l: u8,
        pp: u8,
    ) {
        let p1 = (((!r) & 1) << 7)
            | (((!x) & 1) << 6)
            | (((!b) & 1) << 5)
            | (mmmmm & 0x1F);
        let p2 = ((w & 1) << 7)
            | (((!vvvv) & 0xF) << 3)
            | ((l & 1) << 2)
            | (pp & 0x3);
        self.code.extend_from_slice(&[0xC4, p1, p2]);
    }

    /// Emit 4-byte EVEX prefix (`0x62 P0 P1 P2`) per Intel SDM Vol. 2A Section 2.6.1.
    /// - `r`, `x`, `b`, `r2`: high register bits (0 or 1, NOT inverted)
    /// - `mm`: `1` = `0F`, `2` = `0F 38`, `3` = `0F 3A`
    /// - `w`: 0 or 1
    /// - `vvvv`: low 4 bits of NDS/NDD register (0..15; pass 0 when unused)
    /// - `pp`: `0` = none, `1` = `66`, `2` = `F3`, `3` = `F2`
    /// - `z`: zeroing/merging (0 or 1)
    /// - `ll`: `0` = 128-bit, `1` = 256-bit, `2` = 512-bit
    /// - `bcast`: broadcast / rounding control bit (0 or 1)
    /// - `v2`: bit 4 of `vvvv` (0 or 1, NOT inverted; pass 0 when unused -> encoded as `1`)
    /// - `aaa`: opmask register `k0..k7` (`0` = unmasked)
    #[allow(clippy::too_many_arguments)]
    pub fn emit_evex(
        &mut self,
        r: u8,
        x: u8,
        b: u8,
        r2: u8,
        mm: u8,
        w: u8,
        vvvv: u8,
        pp: u8,
        z: u8,
        ll: u8,
        bcast: u8,
        v2: u8,
        aaa: u8,
    ) {
        let p0 = (((!r) & 1) << 7)
            | (((!x) & 1) << 6)
            | (((!b) & 1) << 5)
            | (((!r2) & 1) << 4)
            | (mm & 0x03);
        let p1 = ((w & 1) << 7)
            | (((!vvvv) & 0xF) << 3)
            | 0x04
            | (pp & 0x03);
        let p2 = ((z & 1) << 7)
            | ((ll & 0x03) << 5)
            | ((bcast & 1) << 4)
            | (((!v2) & 1) << 3)
            | (aaa & 0x07);
        self.code.extend_from_slice(&[0x62, p0, p1, p2]);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_evex_rr(&mut self, reg: u8, rm: u8, vvvv: u8, mm: u8, w: u8, pp: u8, ll: u8, aaa: u8) {
        // In EVEX reg-reg form: reg={r2,r,reg[2:0]}, rm={x,b,rm[2:0]}, vvvv={v2,vvvv[3:0]}.
        self.emit_evex(
            (reg >> 3) & 1,
            (rm >> 4) & 1,
            (rm >> 3) & 1,
            (reg >> 4) & 1,
            mm,
            w,
            vvvv & 0xF,
            pp,
            0,
            ll,
            0,
            (vvvv >> 4) & 1,
            aaa,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_evex_mem(
        &mut self,
        reg: u8,
        base: u8,
        idx: u8,
        vvvv: u8,
        mm: u8,
        w: u8,
        pp: u8,
        ll: u8,
        aaa: u8,
    ) {
        self.emit_evex(
            (reg >> 3) & 1,
            (idx >> 3) & 1,
            (base >> 3) & 1,
            (reg >> 4) & 1,
            mm,
            w,
            vvvv & 0xF,
            pp,
            0,
            ll,
            0,
            (vvvv >> 4) & 1,
            aaa,
        );
    }

    // ---- Stack & basic moves ----

    pub fn push(&mut self, r: u8) {
        self.inst_count += 1;
        if r >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x50 + (r & 7));
    }

    pub fn pop(&mut self, r: u8) {
        self.inst_count += 1;
        if r >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x58 + (r & 7));
    }

    pub fn mov_reg(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.inst_count += 1;
        self.rex_w(src, 0, dst);
        self.code.push(0x89);
        self.emit_modrm_rr(src, dst);
    }

    pub fn mov_r32_imm32(&mut self, dst: u8, val: u32) {
        self.inst_count += 1;
        if val == 0 {
            self.rex(false, dst, 0, dst);
            self.code.push(0x31);
            self.emit_modrm_rr(dst, dst);
            return;
        }
        self.rex(false, 0, 0, dst);
        self.code.push(0xB8 + (dst & 7));
        self.code.extend_from_slice(&val.to_le_bytes());
    }

    pub fn mov_imm64(&mut self, dst: u8, val: u64) {
        if val <= u32::MAX as u64 {
            self.mov_r32_imm32(dst, val as u32);
            return;
        }
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        self.code.push(0xB8 + (dst & 7));
        self.code.extend_from_slice(&val.to_le_bytes());
    }

    /// Materialize a 64-bit immediate without modifying EFLAGS (safe between `cmp`/`test` and `cmovcc`).
    pub fn mov_imm64_noflags(&mut self, dst: u8, val: u64) {
        self.inst_count += 1;
        if val <= u32::MAX as u64 {
            self.rex(false, 0, 0, dst);
            self.code.push(0xB8 + (dst & 7));
            self.code.extend_from_slice(&(val as u32).to_le_bytes());
            return;
        }
        self.rex_w(0, 0, dst);
        self.code.push(0xB8 + (dst & 7));
        self.code.extend_from_slice(&val.to_le_bytes());
    }

    pub fn lea_rip_rodata(&mut self, dst: u8, rodata_off: usize) {
        self.inst_count += 1;
        self.rex_w(dst, 0, 0);
        self.code.push(0x8D);
        self.code.push(((dst & 7) << 3) | 0b101); // mod=00, rm=101 ([rip+disp32])
        let disp_off = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        let next_ip_off = self.code.len();
        self.fixups.push(Fixup {
            disp_off,
            next_ip_off,
            kind: FixupKind::RipRodata(rodata_off),
        });
    }

    pub fn lea_rip_label(&mut self, dst: u8, target: Label) {
        self.inst_count += 1;
        self.rex_w(dst, 0, 0);
        self.code.push(0x8D);
        self.code.push(((dst & 7) << 3) | 0b101);
        let disp_off = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        let next_ip_off = self.code.len();
        self.fixups.push(Fixup {
            disp_off,
            next_ip_off,
            kind: FixupKind::Rel32Label(target),
        });
    }

    /// Load the runtime address of an imported external symbol from the GOT (`mov dst, qword ptr [rip + disp32]`).
    pub fn load_import_addr(&mut self, dst: u8, sym: &str) {
        self.inst_count += 1;
        let slot = self.intern_import(sym);
        self.rex_w(dst, 0, 0);
        self.code.push(0x8B);
        self.code.push(((dst & 7) << 3) | 0b101);
        let disp_off = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        let next_ip_off = self.code.len();
        self.fixups.push(Fixup {
            disp_off,
            next_ip_off,
            kind: FixupKind::RipGot(slot),
        });
    }

    fn got_slot_op(&mut self, opcode: u8, reg: u8, sym: &str, imm8: Option<u8>) {
        self.inst_count += 1;
        let slot = self.intern_import(sym);
        self.rex_w(reg, 0, 0);
        self.code.push(opcode);
        self.code.push(((reg & 7) << 3) | 0b101);
        let disp_off = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        self.code.extend(imm8);
        self.fixups.push(Fixup {
            disp_off,
            next_ip_off: self.code.len(),
            kind: FixupKind::RipGot(slot),
        });
    }

    /// `cmp qword ptr [rip + slot], imm8`. `sym` must be a flag word (see [`FLAG_PREFIX`]).
    pub fn cmp_flag_imm8(&mut self, sym: &str, imm: u8) {
        self.got_slot_op(0x83, 7, sym, Some(imm));
    }

    /// `mov qword ptr [rip + slot], src`. `sym` must be a flag word (see [`FLAG_PREFIX`]).
    pub fn store_flag(&mut self, sym: &str, src: u8) {
        self.got_slot_op(0x89, src, sym, None);
    }

    pub fn lea_rbp_disp(&mut self, dst: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, RBP);
        self.code.push(0x8D);
        self.code.push(0x80 | ((dst & 7) << 3) | (RBP & 7));
        self.code.extend_from_slice(&disp.to_le_bytes());
    }

    /// `lea dst, [base + idx * (1 << scale_log2)]` (`scale_log2` in `0..=3`: 1/2/4/8 scaling).
    pub fn lea_scaled(&mut self, dst: u8, base: u8, idx: u8, scale_log2: u8) {
        self.inst_count += 1;
        self.rex_w(dst, idx, base);
        self.code.push(0x8D);
        self.emit_sib(dst, base, idx, scale_log2);
    }

    // ---- Memory [rbp + disp32], [base + disp32], & [base + idx * scale] ----

    fn emit_modrm_rbp(&mut self, reg: u8, disp: i32) {
        if (-128..=127).contains(&disp) {
            self.code.push(0x40 | ((reg & 7) << 3) | (RBP & 7));
            self.code.push(disp as i8 as u8);
        } else {
            self.code.push(0x80 | ((reg & 7) << 3) | (RBP & 7));
            self.code.extend_from_slice(&disp.to_le_bytes());
        }
    }

    pub fn load_rbp64(&mut self, dst: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, RBP);
        self.code.push(0x8B);
        self.emit_modrm_rbp(dst, disp);
    }

    pub fn store_rbp64(&mut self, disp: i32, src: u8) {
        self.inst_count += 1;
        self.rex_w(src, 0, RBP);
        self.code.push(0x89);
        self.emit_modrm_rbp(src, disp);
    }

    pub fn store_rbp64_imm32(&mut self, disp: i32, imm: i32) {
        self.inst_count += 1;
        self.rex_w(0, 0, RBP);
        self.code.push(0xC7);
        self.emit_modrm_rbp(0, disp);
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    pub fn add_r_rbp64(&mut self, dst: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, RBP);
        self.code.push(0x03);
        self.emit_modrm_rbp(dst, disp);
    }

    pub fn sub_r_rbp64(&mut self, dst: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, RBP);
        self.code.push(0x2B);
        self.emit_modrm_rbp(dst, disp);
    }

    pub fn and_r_rbp64(&mut self, dst: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, RBP);
        self.code.push(0x23);
        self.emit_modrm_rbp(dst, disp);
    }

    pub fn or_r_rbp64(&mut self, dst: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, RBP);
        self.code.push(0x0B);
        self.emit_modrm_rbp(dst, disp);
    }

    pub fn xor_r_rbp64(&mut self, dst: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, RBP);
        self.code.push(0x33);
        self.emit_modrm_rbp(dst, disp);
    }

    pub fn imul_r_rbp64(&mut self, dst: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, RBP);
        self.code.extend_from_slice(&[0x0F, 0xAF]);
        self.emit_modrm_rbp(dst, disp);
    }

    pub fn cmp_r_rbp64(&mut self, lhs: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(lhs, 0, RBP);
        self.code.push(0x3B);
        self.emit_modrm_rbp(lhs, disp);
    }

    pub fn cmp_rbp64_r(&mut self, disp: i32, rhs: u8) {
        self.inst_count += 1;
        self.rex_w(rhs, 0, RBP);
        self.code.push(0x39);
        self.emit_modrm_rbp(rhs, disp);
    }

    pub fn cmp_rbp64_imm32(&mut self, disp: i32, imm: i32) {
        self.inst_count += 1;
        self.rex_w(0, 0, RBP);
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.emit_modrm_rbp(7, disp);
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.emit_modrm_rbp(7, disp);
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn add_rbp64_imm32(&mut self, disp: i32, imm: i32) {
        self.inst_count += 1;
        self.rex_w(0, 0, RBP);
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.emit_modrm_rbp(0, disp);
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.emit_modrm_rbp(0, disp);
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn sub_rbp64_imm32(&mut self, disp: i32, imm: i32) {
        self.inst_count += 1;
        self.rex_w(0, 0, RBP);
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.emit_modrm_rbp(5, disp);
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.emit_modrm_rbp(5, disp);
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn load_mem64(&mut self, dst: u8, base: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, base);
        self.code.push(0x8B);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub fn store_mem64(&mut self, base: u8, disp: i32, src: u8) {
        self.inst_count += 1;
        self.rex_w(src, 0, base);
        self.code.push(0x89);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn mov_rm32_r32(&mut self, base: u8, disp: i32, src: u8) {
        self.store_mem32(base, disp, src);
    }

    pub fn store_mem32(&mut self, base: u8, disp: i32, src: u8) {
        self.inst_count += 1;
        self.rex(false, src, 0, base);
        self.code.push(0x89);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn mov_r32_rm32(&mut self, dst: u8, base: u8, disp: i32) {
        self.load_mem32(dst, base, disp);
    }

    pub fn load_mem32(&mut self, dst: u8, base: u8, disp: i32) {
        self.inst_count += 1;
        self.rex(false, dst, 0, base);
        self.code.push(0x8B);
        self.emit_modrm_disp32(dst, base, disp);
    }

    /// `mov dst32, src32`: clears the upper half of `dst`.
    pub fn mov_r32_r32(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex(false, src, 0, dst);
        self.code.push(0x89);
        self.emit_modrm_rr(src, dst);
    }

    /// Read the byte at `[base]` and keep only flags.
    pub fn touch_mem8(&mut self, base: u8) {
        self.inst_count += 1;
        self.rex(false, 0, 0, base);
        self.code.push(0x80); // cmp byte [base + 0], 0
        self.emit_modrm_disp32(7, base, 0);
        self.code.push(0);
    }

    pub fn movzx_r64_rm8(&mut self, dst: u8, base: u8, disp: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xB6]);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub fn movzx_r64_rm16(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex_w(dst, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xB7]);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub fn store_mem16(&mut self, base: u8, disp: i32, src: u8) {
        self.code.push(0x66);
        self.rex(false, src, 0, base);
        self.code.push(0x89);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn mov_rm8_r8(&mut self, base: u8, disp: i32, src: u8) {
        self.store_mem8(base, disp, src);
    }

    pub fn store_mem8(&mut self, base: u8, disp: i32, src: u8) {
        self.inst_count += 1;
        // Need REX for spl/bpl/sil/dil or r8..r15
        let need_rex = src >= 4 || base >= 8;
        if need_rex {
            let mut b = 0x40;
            if src >= 8 {
                b |= 0x04;
            }
            if base >= 8 {
                b |= 0x01;
            }
            self.code.push(b);
        }
        self.code.push(0x88);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn load_u8_sib(&mut self, dst: u8, base: u8, idx: u8) {
        self.inst_count += 1;
        self.rex_w(dst, idx, base);
        self.code.extend_from_slice(&[0x0F, 0xB6]); // movzx r64, byte [base + idx]
        self.emit_sib(dst, base, idx, 0);
    }

    pub fn load_u16_sib(&mut self, dst: u8, base: u8, idx: u8) {
        self.rex_w(dst, idx, base);
        self.code.extend_from_slice(&[0x0F, 0xB7]); // movzx r64, word [base + idx*2]
        self.emit_sib(dst, base, idx, 1);
    }

    pub fn load_u32_sib(&mut self, dst: u8, base: u8, idx: u8) {
        self.inst_count += 1;
        self.rex(false, dst, idx, base);
        self.code.push(0x8B); // mov r32, dword [base + idx*4] (zero-extends to r64)
        self.emit_sib(dst, base, idx, 2);
    }

    pub fn load_u64_sib(&mut self, dst: u8, base: u8, idx: u8) {
        self.inst_count += 1;
        self.rex_w(dst, idx, base);
        self.code.push(0x8B);
        self.emit_sib(dst, base, idx, 3);
    }

    pub fn store_u8_sib(&mut self, base: u8, idx: u8, src: u8) {
        self.inst_count += 1;
        let mut rex = 0x40;
        if src >= 8 {
            rex |= 0x04;
        }
        if idx >= 8 {
            rex |= 0x02;
        }
        if base >= 8 {
            rex |= 0x01;
        }
        if rex != 0x40 || src >= 4 {
            self.code.push(rex);
        }
        self.code.push(0x88);
        self.emit_sib(src, base, idx, 0);
    }

    pub fn store_u32_sib(&mut self, base: u8, idx: u8, src: u8) {
        self.inst_count += 1;
        self.rex(false, src, idx, base);
        self.code.push(0x89);
        self.emit_sib(src, base, idx, 2);
    }

    pub fn store_u16_sib(&mut self, base: u8, idx: u8, src: u8) {
        self.code.push(0x66);
        self.rex(false, src, idx, base);
        self.code.push(0x89);
        self.emit_sib(src, base, idx, 1);
    }

    pub fn store_u64_sib(&mut self, base: u8, idx: u8, src: u8) {
        self.inst_count += 1;
        self.rex_w(src, idx, base);
        self.code.push(0x89);
        self.emit_sib(src, base, idx, 3);
    }

    // ---- Scalar ALU & Control ----

    pub fn add_reg(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex_w(src, 0, dst);
        self.code.push(0x01);
        self.emit_modrm_rr(src, dst);
    }

    pub fn sub_reg(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex_w(src, 0, dst);
        self.code.push(0x29);
        self.emit_modrm_rr(src, dst);
    }

    pub fn add_imm32(&mut self, dst: u8, imm: i32) {
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC0 | (dst & 7));
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC0 | (dst & 7));
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn sub_imm32(&mut self, dst: u8, imm: i32) {
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xE8 | (dst & 7));
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xE8 | (dst & 7));
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn and_imm32(&mut self, dst: u8, imm: i32) {
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xE0 | (dst & 7));
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xE0 | (dst & 7));
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn or_imm32(&mut self, dst: u8, imm: i32) {
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xC8 | (dst & 7));
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xC8 | (dst & 7));
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn xor_imm32(&mut self, dst: u8, imm: i32) {
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        if (-128..=127).contains(&imm) {
            self.code.push(0x83);
            self.code.push(0xF0 | (dst & 7));
            self.code.push(imm as i8 as u8);
        } else {
            self.code.push(0x81);
            self.code.push(0xF0 | (dst & 7));
            self.code.extend_from_slice(&imm.to_le_bytes());
        }
    }

    pub fn imul_reg(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex_w(dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0xAF]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn imul_imm32(&mut self, dst: u8, src: u8, imm: i32) {
        self.inst_count += 1;
        self.rex_w(dst, 0, src);
        self.code.push(0x69);
        self.emit_modrm_rr(dst, src);
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    /// Unsigned multiply `RAX * rm` -> 128-bit product in `RDX:RAX`.
    pub fn mul_reg(&mut self, rm: u8) {
        self.inst_count += 1;
        self.rex_w(0, 0, rm);
        self.code.push(0xF7);
        self.code.push(0xE0 | (rm & 7));
    }

    /// Unsigned divide `RDX:RAX / rm` -> quotient in `RAX`, remainder in `RDX`.
    pub fn div_reg(&mut self, rm: u8) {
        self.inst_count += 1;
        self.rex_w(0, 0, rm);
        self.code.push(0xF7);
        self.code.push(0xF0 | (rm & 7));
    }

    /// Sign-extend `RAX` into `RDX:RAX` (`CQO`).
    pub fn cqo(&mut self) {
        self.code.extend_from_slice(&[0x48, 0x99]);
    }

    /// Signed divide `RDX:RAX / rm` -> quotient in `RAX`, remainder in `RDX`.
    pub fn idiv_reg(&mut self, rm: u8) {
        self.rex_w(0, 0, rm);
        self.code.push(0xF7);
        self.code.push(0xF8 | (rm & 7));
    }

    pub fn and_reg(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex_w(src, 0, dst);
        self.code.push(0x21);
        self.emit_modrm_rr(src, dst);
    }

    pub fn or_reg(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex_w(src, 0, dst);
        self.code.push(0x09);
        self.emit_modrm_rr(src, dst);
    }

    pub fn xor_reg(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex_w(src, 0, dst);
        self.code.push(0x31);
        self.emit_modrm_rr(src, dst);
    }

    pub fn neg_reg(&mut self, dst: u8) {
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        self.code.push(0xF7);
        self.code.push(0xD8 | (dst & 7));
    }

    // ---- Hardware Atomics (x86-64 LOCK / XCHG / MFENCE) ----

    pub fn mfence(&mut self) {
        self.inst_count += 1;
        self.code.extend_from_slice(&[0x0F, 0xAE, 0xF0]);
    }

    /// Atomic exchange `[base]` <-> `reg` (32-bit, implicit LOCK; zero-extends `reg`).
    pub fn xchg_m32_r(&mut self, base: u8, reg: u8) {
        self.inst_count += 1;
        self.rex(false, reg, 0, base);
        self.code.push(0x87);
        self.emit_modrm_disp32(reg, base, 0);
    }

    /// Atomic exchange `[base]` <-> `reg` (64-bit, implicit LOCK).
    pub fn xchg_m64_r(&mut self, base: u8, reg: u8) {
        self.inst_count += 1;
        self.rex_w(reg, 0, base);
        self.code.push(0x87);
        self.emit_modrm_disp32(reg, base, 0);
    }

    /// `lock xadd dword ptr [base], reg` (returns old value in zero-extended `reg`).
    pub fn lock_xadd_m32_r(&mut self, base: u8, reg: u8) {
        self.inst_count += 1;
        self.code.push(0xF0);
        self.rex(false, reg, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xC1]);
        self.emit_modrm_disp32(reg, base, 0);
    }

    /// `lock xadd qword ptr [base], reg` (returns old value in `reg`).
    pub fn lock_xadd_m64_r(&mut self, base: u8, reg: u8) {
        self.inst_count += 1;
        self.code.push(0xF0);
        self.rex_w(reg, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xC1]);
        self.emit_modrm_disp32(reg, base, 0);
    }

    /// `lock cmpxchg dword ptr [base], reg` (compares `[base]` with `EAX`, sets ZF=1 on success).
    pub fn lock_cmpxchg_m32_r(&mut self, base: u8, reg: u8) {
        self.inst_count += 1;
        self.code.push(0xF0);
        self.rex(false, reg, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xB1]);
        self.emit_modrm_disp32(reg, base, 0);
    }

    /// `lock cmpxchg qword ptr [base], reg` (compares `[base]` with `RAX`, sets ZF=1 on success).
    pub fn lock_cmpxchg_m64_r(&mut self, base: u8, reg: u8) {
        self.inst_count += 1;
        self.code.push(0xF0);
        self.rex_w(reg, 0, base);
        self.code.extend_from_slice(&[0x0F, 0xB1]);
        self.emit_modrm_disp32(reg, base, 0);
    }

    pub fn shl_cl(&mut self, dst: u8) {
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        self.code.push(0xD3);
        self.code.push(0xE0 | (dst & 7));
    }

    pub fn shr_cl(&mut self, dst: u8) {
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        self.code.push(0xD3);
        self.code.push(0xE8 | (dst & 7));
    }

    pub fn sar_cl(&mut self, dst: u8) {
        self.rex_w(0, 0, dst);
        self.code.push(0xD3);
        self.code.push(0xF8 | (dst & 7));
    }

    pub fn shl_imm(&mut self, dst: u8, imm: u8) {
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        self.code.push(0xC1);
        self.code.push(0xE0 | (dst & 7));
        self.code.push(imm & 63);
    }

    pub fn shr_imm(&mut self, dst: u8, imm: u8) {
        self.inst_count += 1;
        self.rex_w(0, 0, dst);
        self.code.push(0xC1);
        self.code.push(0xE8 | (dst & 7));
        self.code.push(imm & 63);
    }

    pub fn sar_imm(&mut self, dst: u8, imm: u8) {
        self.rex_w(0, 0, dst);
        self.code.push(0xC1);
        self.code.push(0xF8 | (dst & 7));
        self.code.push(imm & 63);
    }

    pub fn cmp_reg(&mut self, a: u8, b: u8) {
        self.inst_count += 1;
        self.rex_w(b, 0, a);
        self.code.push(0x39);
        self.emit_modrm_rr(b, a);
    }

    pub fn cmp_r_imm32(&mut self, a: u8, imm: i32) {
        self.cmp_imm32(a, imm);
    }

    pub fn cmp_imm32(&mut self, a: u8, imm: i32) {
        self.inst_count += 1;
        self.rex_w(0, 0, a);
        self.code.push(0x81);
        self.code.push(0xF8 | (a & 7));
        self.code.extend_from_slice(&imm.to_le_bytes());
    }

    pub fn test_r_r(&mut self, a: u8, b: u8) {
        self.test_reg(a, b);
    }

    pub fn test_reg(&mut self, a: u8, b: u8) {
        self.inst_count += 1;
        self.rex_w(b, 0, a);
        self.code.push(0x85);
        self.emit_modrm_rr(b, a);
    }

    pub fn cmovcc_r_r(&mut self, cc: Cc, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex_w(dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x40 | (cc as u8)]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn popcnt_r_r(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex_w(dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0xB8]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn bsf_r_r(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex_w(dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0xBC]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn setcc_zext(&mut self, dst: u8, cc: Cc) {
        self.inst_count += 1;
        if dst >= 4 {
            let mut rex = 0x40;
            if dst >= 8 {
                rex |= 0x01;
            }
            self.code.push(rex);
        }
        self.code.extend_from_slice(&[0x0F, 0x90 | (cc as u8), 0xC0 | (dst & 7)]);
        // movzx dst, dst_low8
        self.rex_w(dst, 0, dst);
        self.code.extend_from_slice(&[0x0F, 0xB6]);
        self.emit_modrm_rr(dst, dst);
    }

    // ---- Scalar SSE2 Floating-Point (`xmm0..xmm15`) ----

    pub fn movaps_x_x(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.inst_count += 1;
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x28]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn movss_x_x(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x10]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn movsd_x_x(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.inst_count += 1;
        self.code.push(0xF2);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x10]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn movss_x_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex(false, dst, 0, base);
        self.code.extend_from_slice(&[0x0F, 0x10]);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub fn movss_m_x(&mut self, base: u8, disp: i32, src: u8) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex(false, src, 0, base);
        self.code.extend_from_slice(&[0x0F, 0x11]);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn movsd_x_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.inst_count += 1;
        self.code.push(0xF2);
        self.rex(false, dst, 0, base);
        self.code.extend_from_slice(&[0x0F, 0x10]);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub fn movsd_m_x(&mut self, base: u8, disp: i32, src: u8) {
        self.inst_count += 1;
        self.code.push(0xF2);
        self.rex(false, src, 0, base);
        self.code.extend_from_slice(&[0x0F, 0x11]);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn movss_x_sib(&mut self, dst: u8, base: u8, idx: u8) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex(false, dst, idx, base);
        self.code.extend_from_slice(&[0x0F, 0x10]);
        self.emit_sib(dst, base, idx, 2);
    }

    pub fn movss_sib_x(&mut self, base: u8, idx: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex(false, src, idx, base);
        self.code.extend_from_slice(&[0x0F, 0x11]);
        self.emit_sib(src, base, idx, 2);
    }

    pub fn movsd_x_sib(&mut self, dst: u8, base: u8, idx: u8) {
        self.inst_count += 1;
        self.code.push(0xF2);
        self.rex(false, dst, idx, base);
        self.code.extend_from_slice(&[0x0F, 0x10]);
        self.emit_sib(dst, base, idx, 3);
    }

    pub fn movsd_sib_x(&mut self, base: u8, idx: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0xF2);
        self.rex(false, src, idx, base);
        self.code.extend_from_slice(&[0x0F, 0x11]);
        self.emit_sib(src, base, idx, 3);
    }

    fn sse_bin_ss(&mut self, op: u8, dst: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, op]);
        self.emit_modrm_rr(dst, src);
    }

    fn sse_bin_sd(&mut self, op: u8, dst: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0xF2);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, op]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn addss(&mut self, dst: u8, src: u8) { self.sse_bin_ss(0x58, dst, src); }
    pub fn subss(&mut self, dst: u8, src: u8) { self.sse_bin_ss(0x5C, dst, src); }
    pub fn mulss(&mut self, dst: u8, src: u8) { self.sse_bin_ss(0x59, dst, src); }
    pub fn divss(&mut self, dst: u8, src: u8) { self.sse_bin_ss(0x5E, dst, src); }
    pub fn sqrtss(&mut self, dst: u8, src: u8) { self.sse_bin_ss(0x51, dst, src); }
    pub fn minss(&mut self, dst: u8, src: u8) { self.sse_bin_ss(0x5D, dst, src); }
    pub fn maxss(&mut self, dst: u8, src: u8) { self.sse_bin_ss(0x5F, dst, src); }

    pub fn addsd(&mut self, dst: u8, src: u8) { self.sse_bin_sd(0x58, dst, src); }
    pub fn subsd(&mut self, dst: u8, src: u8) { self.sse_bin_sd(0x5C, dst, src); }
    pub fn mulsd(&mut self, dst: u8, src: u8) { self.sse_bin_sd(0x59, dst, src); }
    pub fn divsd(&mut self, dst: u8, src: u8) { self.sse_bin_sd(0x5E, dst, src); }
    pub fn sqrtsd(&mut self, dst: u8, src: u8) { self.sse_bin_sd(0x51, dst, src); }
    pub fn minsd(&mut self, dst: u8, src: u8) { self.sse_bin_sd(0x5D, dst, src); }
    pub fn maxsd(&mut self, dst: u8, src: u8) { self.sse_bin_sd(0x5F, dst, src); }

    /// SSE4.1 `roundss xmm_dst, xmm_src, imm8` (`0`=nearest-even, `1`=floor, `2`=ceil, `3`=trunc).
    pub fn roundss(&mut self, dst: u8, src: u8, imm8: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x3A, 0x0A]);
        self.emit_modrm_rr(dst, src);
        self.code.push(imm8);
    }

    /// SSE4.1 `roundsd xmm_dst, xmm_src, imm8` (`0`=nearest-even, `1`=floor, `2`=ceil, `3`=trunc).
    pub fn roundsd(&mut self, dst: u8, src: u8, imm8: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x3A, 0x0B]);
        self.emit_modrm_rr(dst, src);
        self.code.push(imm8);
    }

    pub fn ucomiss(&mut self, a: u8, b: u8) {
        self.inst_count += 1;
        self.rex(false, a, 0, b);
        self.code.extend_from_slice(&[0x0F, 0x2E]);
        self.emit_modrm_rr(a, b);
    }

    pub fn ucomisd(&mut self, a: u8, b: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, a, 0, b);
        self.code.extend_from_slice(&[0x0F, 0x2E]);
        self.emit_modrm_rr(a, b);
    }

    pub fn xorps(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x57]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn xorpd(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x57]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn andps(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x54]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn andpd(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x54]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn movd_x_r32(&mut self, xmm: u8, gpr: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, xmm, 0, gpr);
        self.code.extend_from_slice(&[0x0F, 0x6E]);
        self.emit_modrm_rr(xmm, gpr);
    }

    pub fn movd_r32_x(&mut self, gpr: u8, xmm: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, xmm, 0, gpr);
        self.code.extend_from_slice(&[0x0F, 0x7E]);
        self.emit_modrm_rr(xmm, gpr);
    }

    pub fn movq_x_r64(&mut self, xmm: u8, gpr: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex_w(xmm, 0, gpr);
        self.code.extend_from_slice(&[0x0F, 0x6E]);
        self.emit_modrm_rr(xmm, gpr);
    }

    pub fn movq_r64_x(&mut self, gpr: u8, xmm: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex_w(xmm, 0, gpr);
        self.code.extend_from_slice(&[0x0F, 0x7E]);
        self.emit_modrm_rr(xmm, gpr);
    }

    pub fn cvtss2sd(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x5A]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn cvtsd2ss(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0xF2);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x5A]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn cvtsi2ss_r64(&mut self, dst_xmm: u8, src_gpr: u8) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex_w(dst_xmm, 0, src_gpr);
        self.code.extend_from_slice(&[0x0F, 0x2A]);
        self.emit_modrm_rr(dst_xmm, src_gpr);
    }

    pub fn cvtsi2sd_r64(&mut self, dst_xmm: u8, src_gpr: u8) {
        self.inst_count += 1;
        self.code.push(0xF2);
        self.rex_w(dst_xmm, 0, src_gpr);
        self.code.extend_from_slice(&[0x0F, 0x2A]);
        self.emit_modrm_rr(dst_xmm, src_gpr);
    }

    pub fn cvttss2si_r64(&mut self, dst_gpr: u8, src_xmm: u8) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex_w(dst_gpr, 0, src_xmm);
        self.code.extend_from_slice(&[0x0F, 0x2C]);
        self.emit_modrm_rr(dst_gpr, src_xmm);
    }

    pub fn cvttsd2si_r64(&mut self, dst_gpr: u8, src_xmm: u8) {
        self.inst_count += 1;
        self.code.push(0xF2);
        self.rex_w(dst_gpr, 0, src_xmm);
        self.code.extend_from_slice(&[0x0F, 0x2C]);
        self.emit_modrm_rr(dst_gpr, src_xmm);
    }

    // ---- 128-bit SSE2 / SSSE3 / SSE4.2 SIMD (`xmm0..xmm15`) ----

    pub fn store_xmm_rbp(&mut self, disp: i32, xmm: u8) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex(false, xmm, 0, RBP);
        self.code.extend_from_slice(&[0x0F, 0x7F]); // movdqu [rbp+disp32], xmm
        self.code.push(0x80 | ((xmm & 7) << 3) | (RBP & 7));
        self.code.extend_from_slice(&disp.to_le_bytes());
    }

    pub fn load_xmm_rbp(&mut self, xmm: u8, disp: i32) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex(false, xmm, 0, RBP);
        self.code.extend_from_slice(&[0x0F, 0x6F]); // movdqu xmm, [rbp+disp32]
        self.code.push(0x80 | ((xmm & 7) << 3) | (RBP & 7));
        self.code.extend_from_slice(&disp.to_le_bytes());
    }

    pub fn load_xmm_sib(&mut self, xmm: u8, base: u8, idx: u8) {
        self.inst_count += 1;
        self.code.push(0xF3);
        self.rex(false, xmm, idx, base);
        self.code.extend_from_slice(&[0x0F, 0x6F]); // movdqu xmm, [base + idx]
        self.emit_sib(xmm, base, idx, 0);
    }

    pub fn movups_x_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.inst_count += 1;
        self.rex(false, dst, 0, base);
        self.code.extend_from_slice(&[0x0F, 0x10]);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub fn movups_m_x(&mut self, base: u8, disp: i32, src: u8) {
        self.inst_count += 1;
        self.rex(false, src, 0, base);
        self.code.extend_from_slice(&[0x0F, 0x11]);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn movups_x_sib(&mut self, dst: u8, base: u8, idx: u8, scale_log2: u8) {
        self.inst_count += 1;
        self.rex(false, dst, idx, base);
        self.code.extend_from_slice(&[0x0F, 0x10]);
        self.emit_sib(dst, base, idx, scale_log2);
    }

    pub fn movups_sib_x(&mut self, base: u8, idx: u8, scale_log2: u8, src: u8) {
        self.inst_count += 1;
        self.rex(false, src, idx, base);
        self.code.extend_from_slice(&[0x0F, 0x11]);
        self.emit_sib(src, base, idx, scale_log2);
    }

    pub fn shufps(&mut self, dst: u8, src: u8, imm8: u8) {
        self.inst_count += 1;
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0xC6]);
        self.emit_modrm_rr(dst, src);
        self.code.push(imm8);
    }

    pub fn movhlps(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x12]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn unpckhpd(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x15]);
        self.emit_modrm_rr(dst, src);
    }

    fn sse_bin_ps(&mut self, op: u8, dst: u8, src: u8) {
        self.inst_count += 1;
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, op]);
        self.emit_modrm_rr(dst, src);
    }

    fn sse_bin_pd(&mut self, op: u8, dst: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, op]);
        self.emit_modrm_rr(dst, src);
    }

    pub fn addps(&mut self, dst: u8, src: u8) { self.sse_bin_ps(0x58, dst, src); }
    pub fn subps(&mut self, dst: u8, src: u8) { self.sse_bin_ps(0x5C, dst, src); }
    pub fn mulps(&mut self, dst: u8, src: u8) { self.sse_bin_ps(0x59, dst, src); }
    pub fn divps(&mut self, dst: u8, src: u8) { self.sse_bin_ps(0x5E, dst, src); }
    pub fn minps(&mut self, dst: u8, src: u8) { self.sse_bin_ps(0x5D, dst, src); }
    pub fn maxps(&mut self, dst: u8, src: u8) { self.sse_bin_ps(0x5F, dst, src); }
    pub fn paddb(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0xFC, dst, src); }
    pub fn psubb(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0xF8, dst, src); }
    pub fn pavgb(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0xE0, dst, src); }
    pub fn por(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0xEB, dst, src); }
    pub fn pand(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0xDB, dst, src); }
    pub fn pxor(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0xEF, dst, src); }
    pub fn pandn(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0xDF, dst, src); }

    /// SSSE3 `pshufb xmm_dst, xmm_idx`.
    pub fn pshufb(&mut self, dst: u8, src: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x38, 0x00]);
        self.emit_modrm_rr(dst, src);
    }

    /// SSSE3 `palignr xmm_dst, xmm_src, imm8` (`(dst : src) >> (imm8 * 8)`).
    pub fn palignr(&mut self, dst: u8, src: u8, imm8: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x3A, 0x0F]);
        self.emit_modrm_rr(dst, src);
        self.code.push(imm8);
    }

    /// SSE2 `pshuflw xmm_dst, xmm_src, imm8`.
    pub fn pshuflw(&mut self, dst: u8, src: u8, imm8: u8) {
        self.inst_count += 1;
        self.code.push(0xF2);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x70]);
        self.emit_modrm_rr(dst, src);
        self.code.push(imm8);
    }

    /// SSE2 `pshufd xmm_dst, xmm_src, imm8`.
    pub fn pshufd(&mut self, dst: u8, src: u8, imm8: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, dst, 0, src);
        self.code.extend_from_slice(&[0x0F, 0x70]);
        self.emit_modrm_rr(dst, src);
        self.code.push(imm8);
    }

    pub fn paddw(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0xFD, dst, src); }
    pub fn psubw(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0xF9, dst, src); }
    pub fn pmullw(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0xD5, dst, src); }
    pub fn packuswb(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0x67, dst, src); }
    pub fn psraw_xmm(&mut self, dst: u8, src_cnt: u8) { self.sse_bin_pd(0xE1, dst, src_cnt); }

    /// SSE2 `psraw xmm_dst, imm8` (`66 [REX] 0F 71 /4 ib`).
    pub fn psraw_imm(&mut self, dst: u8, imm8: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, 0, 0, dst);
        self.code.extend_from_slice(&[0x0F, 0x71]);
        self.emit_modrm_rr(4, dst);
        self.code.push(imm8);
    }

    pub fn pmovmskb(&mut self, gpr_dst: u8, xmm_src: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, gpr_dst, 0, xmm_src);
        self.code.extend_from_slice(&[0x0F, 0xD7]);
        self.emit_modrm_rr(gpr_dst, xmm_src);
    }

    pub fn addpd(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0x58, dst, src); }
    pub fn subpd(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0x5C, dst, src); }
    pub fn mulpd(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0x59, dst, src); }
    pub fn divpd(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0x5E, dst, src); }
    pub fn minpd(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0x5D, dst, src); }
    pub fn maxpd(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0x5F, dst, src); }
    pub fn unpcklpd(&mut self, dst: u8, src: u8) { self.sse_bin_pd(0x14, dst, src); }

    pub fn splat_u8_xmm(&mut self, xmm_dst: u8, gpr_src: u8, xmm_zero_tmp: u8) {
        self.inst_count += 2;
        // pxor xmm_zero, xmm_zero
        self.code.push(0x66);
        self.rex(false, xmm_zero_tmp, 0, xmm_zero_tmp);
        self.code.extend_from_slice(&[0x0F, 0xEF]);
        self.emit_modrm_rr(xmm_zero_tmp, xmm_zero_tmp);
        // movd xmm_dst, r32
        self.movd_x_r32(xmm_dst, gpr_src);
        // pshufb xmm_dst, xmm_zero (broadcasts byte 0 to all 16 lanes!)
        self.code.push(0x66);
        self.rex(false, xmm_dst, 0, xmm_zero_tmp);
        self.code.extend_from_slice(&[0x0F, 0x38, 0x00]);
        self.emit_modrm_rr(xmm_dst, xmm_zero_tmp);
    }

    pub fn pcmpeqb(&mut self, xmm_dst: u8, xmm_src: u8) {
        self.inst_count += 1;
        self.code.push(0x66);
        self.rex(false, xmm_dst, 0, xmm_src);
        self.code.extend_from_slice(&[0x0F, 0x74]);
        self.emit_modrm_rr(xmm_dst, xmm_src);
    }

    pub fn pmovmskb_popcnt(&mut self, gpr_dst: u8, xmm_src: u8) {
        self.inst_count += 1;
        // pmovmskb r32, xmm
        self.code.push(0x66);
        self.rex(false, gpr_dst, 0, xmm_src);
        self.code.extend_from_slice(&[0x0F, 0xD7]);
        self.emit_modrm_rr(gpr_dst, xmm_src);
        // popcnt r32, r32
        self.code.push(0xF3);
        self.rex(false, gpr_dst, 0, gpr_dst);
        self.code.extend_from_slice(&[0x0F, 0xB8]);
        self.emit_modrm_rr(gpr_dst, gpr_dst);
    }

    // ---- 256-bit VEX / AVX2 / FMA3 (`ymm0..ymm15`) ----

    pub fn vzeroupper(&mut self) {
        self.inst_count += 1;
        self.code.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }

    pub fn vmovups_y_y(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (src >> 3) & 1, 1, 0, 0, 1, 0);
        self.code.push(0x10);
        self.emit_modrm_rr(dst, src);
    }

    pub fn vmovups_y_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (base >> 3) & 1, 1, 0, 0, 1, 0);
        self.code.push(0x10);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub fn vmovups_m_y(&mut self, base: u8, disp: i32, src: u8) {
        self.inst_count += 1;
        self.emit_vex3((src >> 3) & 1, 0, (base >> 3) & 1, 1, 0, 0, 1, 0);
        self.code.push(0x11);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn vmovups_y_sib(&mut self, dst: u8, base: u8, idx: u8, scale_log2: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, (idx >> 3) & 1, (base >> 3) & 1, 1, 0, 0, 1, 0);
        self.code.push(0x10);
        self.emit_sib(dst, base, idx, scale_log2);
    }

    pub fn vmovups_sib_y(&mut self, base: u8, idx: u8, scale_log2: u8, src: u8) {
        self.inst_count += 1;
        self.emit_vex3((src >> 3) & 1, (idx >> 3) & 1, (base >> 3) & 1, 1, 0, 0, 1, 0);
        self.code.push(0x11);
        self.emit_sib(src, base, idx, scale_log2);
    }

    pub fn vmovdqu_y_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (base >> 3) & 1, 1, 0, 0, 1, 2);
        self.code.push(0x6F);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub fn vmovdqu_m_y(&mut self, base: u8, disp: i32, src: u8) {
        self.inst_count += 1;
        self.emit_vex3((src >> 3) & 1, 0, (base >> 3) & 1, 1, 0, 0, 1, 2);
        self.code.push(0x7F);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn vmovdqu_y_sib(&mut self, dst: u8, base: u8, idx: u8, scale_log2: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, (idx >> 3) & 1, (base >> 3) & 1, 1, 0, 0, 1, 2);
        self.code.push(0x6F);
        self.emit_sib(dst, base, idx, scale_log2);
    }

    pub fn vmovdqu_sib_y(&mut self, base: u8, idx: u8, scale_log2: u8, src: u8) {
        self.inst_count += 1;
        self.emit_vex3((src >> 3) & 1, (idx >> 3) & 1, (base >> 3) & 1, 1, 0, 0, 1, 2);
        self.code.push(0x7F);
        self.emit_sib(src, base, idx, scale_log2);
    }

    pub fn vbroadcastss_y_x(&mut self, dst_y: u8, src_x: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst_y >> 3) & 1, 0, (src_x >> 3) & 1, 2, 0, 0, 1, 1);
        self.code.push(0x18);
        self.emit_modrm_rr(dst_y, src_x);
    }

    pub fn vbroadcastsd_y_x(&mut self, dst_y: u8, src_x: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst_y >> 3) & 1, 0, (src_x >> 3) & 1, 2, 0, 0, 1, 1);
        self.code.push(0x19);
        self.emit_modrm_rr(dst_y, src_x);
    }

    pub fn vpbroadcastb_y_x(&mut self, dst_y: u8, src_x: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst_y >> 3) & 1, 0, (src_x >> 3) & 1, 2, 0, 0, 1, 1);
        self.code.push(0x78);
        self.emit_modrm_rr(dst_y, src_x);
    }

    fn avx_bin_ps_y(&mut self, op: u8, dst: u8, src1: u8, src2: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (src2 >> 3) & 1, 1, 0, src1, 1, 0);
        self.code.push(op);
        self.emit_modrm_rr(dst, src2);
    }

    fn avx_bin_pd_y(&mut self, op: u8, dst: u8, src1: u8, src2: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (src2 >> 3) & 1, 1, 0, src1, 1, 1);
        self.code.push(op);
        self.emit_modrm_rr(dst, src2);
    }

    pub fn vaddps_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_ps_y(0x58, dst, s1, s2); }
    pub fn vsubps_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_ps_y(0x5C, dst, s1, s2); }
    pub fn vmulps_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_ps_y(0x59, dst, s1, s2); }
    pub fn vdivps_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_ps_y(0x5E, dst, s1, s2); }
    pub fn vminps_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_ps_y(0x5D, dst, s1, s2); }
    pub fn vmaxps_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_ps_y(0x5F, dst, s1, s2); }

    pub fn vaddpd_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_pd_y(0x58, dst, s1, s2); }
    pub fn vsubpd_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_pd_y(0x5C, dst, s1, s2); }
    pub fn vmulpd_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_pd_y(0x59, dst, s1, s2); }
    pub fn vdivpd_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_pd_y(0x5E, dst, s1, s2); }
    pub fn vminpd_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_pd_y(0x5D, dst, s1, s2); }
    pub fn vmaxpd_y(&mut self, dst: u8, s1: u8, s2: u8) { self.avx_bin_pd_y(0x5F, dst, s1, s2); }

    /// FMA3 256-bit `f32x8`: `dst = src1 * src2 + dst`.
    pub fn vfmadd231ps_y(&mut self, dst: u8, src1: u8, src2: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (src2 >> 3) & 1, 2, 0, src1, 1, 1);
        self.code.push(0xB8);
        self.emit_modrm_rr(dst, src2);
    }

    /// FMA3 256-bit `f64x4`: `dst = src1 * src2 + dst`.
    pub fn vfmadd231pd_y(&mut self, dst: u8, src1: u8, src2: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (src2 >> 3) & 1, 2, 1, src1, 1, 1);
        self.code.push(0xB8);
        self.emit_modrm_rr(dst, src2);
    }

    /// FMA3 128-bit `f32x4`: `dst = src1 * src2 + dst`.
    pub fn vfmadd231ps_x(&mut self, dst: u8, src1: u8, src2: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (src2 >> 3) & 1, 2, 0, src1, 0, 1);
        self.code.push(0xB8);
        self.emit_modrm_rr(dst, src2);
    }

    /// FMA3 128-bit `f64x2`: `dst = src1 * src2 + dst`.
    pub fn vfmadd231pd_x(&mut self, dst: u8, src1: u8, src2: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (src2 >> 3) & 1, 2, 1, src1, 0, 1);
        self.code.push(0xB8);
        self.emit_modrm_rr(dst, src2);
    }

    /// FMA3 scalar `f32`: `dst = src1 * src2 + dst`.
    pub fn vfmadd231ss(&mut self, dst: u8, src1: u8, src2: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (src2 >> 3) & 1, 2, 0, src1, 0, 1);
        self.code.push(0xB9);
        self.emit_modrm_rr(dst, src2);
    }

    /// FMA3 scalar `f64`: `dst = src1 * src2 + dst`.
    pub fn vfmadd231sd(&mut self, dst: u8, src1: u8, src2: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst >> 3) & 1, 0, (src2 >> 3) & 1, 2, 1, src1, 0, 1);
        self.code.push(0xB9);
        self.emit_modrm_rr(dst, src2);
    }

    /// `vextractf128 dst_xmm, src_ymm, imm8` (MR encoding: `ModRM.reg = src_ymm`, `ModRM.rm = dst_xmm`).
    pub fn vextractf128_x_y(&mut self, dst_x: u8, src_y: u8, imm8: u8) {
        self.inst_count += 1;
        self.emit_vex3((src_y >> 3) & 1, 0, (dst_x >> 3) & 1, 3, 0, 0, 1, 1);
        self.code.push(0x19);
        self.emit_modrm_rr(src_y, dst_x);
        self.code.push(imm8);
    }

    pub fn vpcmpeqb_y(&mut self, dst: u8, a: u8, b: u8) {
        self.avx_bin_pd_y(0x74, dst, a, b);
    }

    pub fn vpaddb_y(&mut self, dst: u8, a: u8, b: u8) { self.avx_bin_pd_y(0xFC, dst, a, b); }
    pub fn vpsubb_y(&mut self, dst: u8, a: u8, b: u8) { self.avx_bin_pd_y(0xF8, dst, a, b); }
    pub fn vpor_y(&mut self, dst: u8, a: u8, b: u8) { self.avx_bin_pd_y(0xEB, dst, a, b); }
    pub fn vpxor_y(&mut self, dst: u8, a: u8, b: u8) { self.avx_bin_pd_y(0xEF, dst, a, b); }
    pub fn vpavgb_y(&mut self, dst: u8, a: u8, b: u8) { self.avx_bin_pd_y(0xE0, dst, a, b); }
    pub fn vpand_y(&mut self, dst: u8, a: u8, b: u8) { self.avx_bin_pd_y(0xDB, dst, a, b); }
    pub fn vpandn_y(&mut self, dst: u8, a: u8, b: u8) { self.avx_bin_pd_y(0xDF, dst, a, b); }

    pub fn vpmovmskb_r32_y(&mut self, dst_gpr: u8, src_y: u8) {
        self.inst_count += 1;
        self.emit_vex3((dst_gpr >> 3) & 1, 0, (src_y >> 3) & 1, 1, 0, 0, 1, 1);
        self.code.push(0xD7);
        self.emit_modrm_rr(dst_gpr, src_y);
    }

    /// `kmovq r64, k_src`: `VEX.L0.F2.0F.W1 93 /r`.
    pub fn kmovq_r64_k(&mut self, dst_gpr: u8, k_src: u8) {
        self.inst_count += 1;
        debug_assert!(k_src < 8);
        self.emit_vex3((dst_gpr >> 3) & 1, 0, 0, 1, 1, 0, 0, 3);
        self.code.push(0x93);
        self.emit_modrm_rr(dst_gpr, k_src);
    }

    // ---- 512-bit EVEX / AVX-512 (`zmm0..zmm31` + opmasks `k1..k7`) ----

    pub fn vmovups_z_z(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.inst_count += 1;
        self.emit_evex_rr(dst, src, 0, 1, 0, 0, 2, 0);
        self.code.push(0x10);
        self.emit_modrm_rr(dst, src);
    }

    pub fn vmovups_z_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.inst_count += 1;
        self.emit_evex_mem(dst, base, 0, 0, 1, 0, 0, 2, 0);
        self.code.push(0x10);
        self.emit_modrm_disp32(dst, base, disp);
    }

    pub fn vmovups_m_z(&mut self, base: u8, disp: i32, src: u8) {
        self.inst_count += 1;
        self.emit_evex_mem(src, base, 0, 0, 1, 0, 0, 2, 0);
        self.code.push(0x11);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn vmovups_z_sib(&mut self, dst: u8, base: u8, idx: u8, scale_log2: u8) {
        self.inst_count += 1;
        self.emit_evex_mem(dst, base, idx, 0, 1, 0, 0, 2, 0);
        self.code.push(0x10);
        self.emit_sib(dst, base, idx, scale_log2);
    }

    pub fn vmovups_sib_z(&mut self, base: u8, idx: u8, scale_log2: u8, src: u8) {
        self.inst_count += 1;
        self.emit_evex_mem(src, base, idx, 0, 1, 0, 0, 2, 0);
        self.code.push(0x11);
        self.emit_sib(src, base, idx, scale_log2);
    }

    /// `vmovdqu8 zmm, [base + disp32]`: `EVEX.512.F2.0F.W0 6F /r`.
    pub fn vmovdqu8_z_m(&mut self, dst: u8, base: u8, disp: i32) {
        self.inst_count += 1;
        self.emit_evex_mem(dst, base, 0, 0, 1, 0, 3, 2, 0);
        self.code.push(0x6F);
        self.emit_modrm_disp32(dst, base, disp);
    }

    /// `vmovdqu8 [base + disp32], zmm`: `EVEX.512.F2.0F.W0 7F /r`.
    pub fn vmovdqu8_m_z(&mut self, base: u8, disp: i32, src: u8) {
        self.inst_count += 1;
        self.emit_evex_mem(src, base, 0, 0, 1, 0, 3, 2, 0);
        self.code.push(0x7F);
        self.emit_modrm_disp32(src, base, disp);
    }

    pub fn vmovdqu8_z_sib(&mut self, dst: u8, base: u8, idx: u8, scale_log2: u8) {
        self.inst_count += 1;
        self.emit_evex_mem(dst, base, idx, 0, 1, 0, 3, 2, 0);
        self.code.push(0x6F);
        self.emit_sib(dst, base, idx, scale_log2);
    }

    pub fn vmovdqu8_sib_z(&mut self, base: u8, idx: u8, scale_log2: u8, src: u8) {
        self.inst_count += 1;
        self.emit_evex_mem(src, base, idx, 0, 1, 0, 3, 2, 0);
        self.code.push(0x7F);
        self.emit_sib(src, base, idx, scale_log2);
    }

    pub fn vbroadcastss_z_x(&mut self, dst_z: u8, src_x: u8) {
        self.inst_count += 1;
        self.emit_evex_rr(dst_z, src_x, 0, 2, 0, 1, 2, 0);
        self.code.push(0x18);
        self.emit_modrm_rr(dst_z, src_x);
    }

    pub fn vbroadcastsd_z_x(&mut self, dst_z: u8, src_x: u8) {
        self.inst_count += 1;
        self.emit_evex_rr(dst_z, src_x, 0, 2, 1, 1, 2, 0);
        self.code.push(0x19);
        self.emit_modrm_rr(dst_z, src_x);
    }

    pub fn vpbroadcastb_z_x(&mut self, dst_z: u8, src_x: u8) {
        self.inst_count += 1;
        self.emit_evex_rr(dst_z, src_x, 0, 2, 0, 1, 2, 0);
        self.code.push(0x78);
        self.emit_modrm_rr(dst_z, src_x);
    }

    fn avx512_bin_ps_z(&mut self, op: u8, dst: u8, s1: u8, s2: u8) {
        self.inst_count += 1;
        self.emit_evex_rr(dst, s2, s1, 1, 0, 0, 2, 0);
        self.code.push(op);
        self.emit_modrm_rr(dst, s2);
    }

    fn avx512_bin_pd_z(&mut self, op: u8, dst: u8, s1: u8, s2: u8) {
        self.inst_count += 1;
        self.emit_evex_rr(dst, s2, s1, 1, 1, 1, 2, 0);
        self.code.push(op);
        self.emit_modrm_rr(dst, s2);
    }

    pub fn vaddps_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_ps_z(0x58, d, s1, s2); }
    pub fn vsubps_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_ps_z(0x5C, d, s1, s2); }
    pub fn vmulps_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_ps_z(0x59, d, s1, s2); }
    pub fn vdivps_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_ps_z(0x5E, d, s1, s2); }
    pub fn vminps_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_ps_z(0x5D, d, s1, s2); }
    pub fn vmaxps_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_ps_z(0x5F, d, s1, s2); }

    pub fn vaddpd_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pd_z(0x58, d, s1, s2); }
    pub fn vsubpd_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pd_z(0x5C, d, s1, s2); }
    pub fn vmulpd_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pd_z(0x59, d, s1, s2); }
    pub fn vdivpd_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pd_z(0x5E, d, s1, s2); }
    pub fn vminpd_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pd_z(0x5D, d, s1, s2); }
    pub fn vmaxpd_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pd_z(0x5F, d, s1, s2); }

    /// AVX-512F 512-bit `f32x16`: `dst = src1 * src2 + dst`.
    pub fn vfmadd231ps_z(&mut self, dst: u8, src1: u8, src2: u8) {
        self.inst_count += 1;
        self.emit_evex_rr(dst, src2, src1, 2, 0, 1, 2, 0);
        self.code.push(0xB8);
        self.emit_modrm_rr(dst, src2);
    }

    /// AVX-512F 512-bit `f64x8`: `dst = src1 * src2 + dst`.
    pub fn vfmadd231pd_z(&mut self, dst: u8, src1: u8, src2: u8) {
        self.inst_count += 1;
        self.emit_evex_rr(dst, src2, src1, 2, 1, 1, 2, 0);
        self.code.push(0xB8);
        self.emit_modrm_rr(dst, src2);
    }

    /// `vextractf32x8 dst_ymm, src_zmm, imm8` (`EVEX.512.66.0F3A.W0 1B /r ib`, MR encoding).
    pub fn vextractf32x8_y_z(&mut self, dst_y: u8, src_z: u8, imm8: u8) {
        self.inst_count += 1;
        self.emit_evex_rr(src_z, dst_y, 0, 3, 0, 1, 2, 0);
        self.code.push(0x1B);
        self.emit_modrm_rr(src_z, dst_y);
        self.code.push(imm8);
    }

    /// `vextractf64x4 dst_ymm, src_zmm, imm8` (`EVEX.512.66.0F3A.W1 1B /r ib`, MR encoding).
    pub fn vextractf64x4_y_z(&mut self, dst_y: u8, src_z: u8, imm8: u8) {
        self.inst_count += 1;
        self.emit_evex_rr(src_z, dst_y, 0, 3, 1, 1, 2, 0);
        self.code.push(0x1B);
        self.emit_modrm_rr(src_z, dst_y);
        self.code.push(imm8);
    }

    /// `vpcmpeqb k_dst, z_a, z_b` (`EVEX.512.66.0F.W0 74 /r`, AVX512BW -> 64-bit opmask in `k_dst`).
    pub fn vpcmpeqb_k_z_z(&mut self, k_dst: u8, z_a: u8, z_b: u8) {
        self.inst_count += 1;
        debug_assert!(k_dst < 8);
        self.emit_evex_rr(k_dst, z_b, z_a, 1, 0, 1, 2, 0);
        self.code.push(0x74);
        self.emit_modrm_rr(k_dst, z_b);
    }

    fn avx512_bin_pb_z(&mut self, op: u8, dst: u8, s1: u8, s2: u8) {
        self.inst_count += 1;
        // EVEX.512.66.0F.W0 op /r
        self.emit_evex_rr(dst, s2, s1, 1, 0, 1, 2, 0);
        self.code.push(op);
        self.emit_modrm_rr(dst, s2);
    }

    pub fn vpaddb_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pb_z(0xFC, d, s1, s2); }
    pub fn vpsubb_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pb_z(0xF8, d, s1, s2); }
    pub fn vpavgb_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pb_z(0xE0, d, s1, s2); }
    pub fn vpord_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pb_z(0xEB, d, s1, s2); }
    pub fn vpxord_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pb_z(0xEF, d, s1, s2); }
    pub fn vpandd_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pb_z(0xDB, d, s1, s2); }
    pub fn vpandnd_z(&mut self, d: u8, s1: u8, s2: u8) { self.avx512_bin_pb_z(0xDF, d, s1, s2); }

    /// `vptestmb k_dst, z_a, z_b` (`EVEX.512.66.0F38.W0 26 /r`, AVX512BW -> k_dst[i] = ((z_a[i] & z_b[i]) != 0)).
    pub fn vptestmb_k_z_z(&mut self, k_dst: u8, z_a: u8, z_b: u8) {
        self.inst_count += 1;
        debug_assert!(k_dst < 8);
        self.emit_evex_rr(k_dst, z_b, z_a, 2, 0, 1, 2, 0);
        self.code.push(0x26);
        self.emit_modrm_rr(k_dst, z_b);
    }

    /// `vpmovb2m k_dst, z_src` (`EVEX.512.F3.0F38.W0 29 /r`, AVX512BW -> k_dst[i] = MSB(z_src[i])).
    pub fn vpmovb2m_k_z(&mut self, k_dst: u8, z_src: u8) {
        self.inst_count += 1;
        debug_assert!(k_dst < 8);
        self.emit_evex_rr(k_dst, z_src, 0, 2, 0, 2, 2, 0);
        self.code.push(0x29);
        self.emit_modrm_rr(k_dst, z_src);
    }

    pub fn cpuid(&mut self) {
        self.inst_count += 1;
        self.code.extend_from_slice(&[0x0F, 0xA2]);
    }

    pub fn xgetbv(&mut self) {
        self.inst_count += 1;
        self.code.extend_from_slice(&[0x0F, 0x01, 0xD0]);
    }

    // ---- Control Flow & Dynamic Calls ----

    pub fn jmp(&mut self, target: Label) {
        self.inst_count += 1;
        self.code.push(0xE9);
        let disp_off = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        let next_ip_off = self.code.len();
        self.fixups.push(Fixup {
            disp_off,
            next_ip_off,
            kind: FixupKind::Rel32Label(target),
        });
    }

    pub fn jcc(&mut self, cc: Cc, target: Label) {
        self.inst_count += 1;
        self.code.extend_from_slice(&[0x0F, 0x80 | (cc as u8)]);
        let disp_off = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        let next_ip_off = self.code.len();
        self.fixups.push(Fixup {
            disp_off,
            next_ip_off,
            kind: FixupKind::Rel32Label(target),
        });
    }

    pub fn call_label(&mut self, target: Label) {
        self.inst_count += 1;
        self.code.push(0xE8);
        let disp_off = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        let next_ip_off = self.code.len();
        self.fixups.push(Fixup {
            disp_off,
            next_ip_off,
            kind: FixupKind::Rel32Label(target),
        });
    }

    /// Indirect call through `.got` entry resolved by Linux dynamic linker (`call qword ptr [rip+disp32]`).
    pub fn call_import(&mut self, sym: &str) {
        self.inst_count += 1;
        let slot = self.intern_import(sym);
        self.code.extend_from_slice(&[0xFF, 0x15]);
        let disp_off = self.code.len();
        self.code.extend_from_slice(&0i32.to_le_bytes());
        let next_ip_off = self.code.len();
        self.fixups.push(Fixup {
            disp_off,
            next_ip_off,
            kind: FixupKind::RipGot(slot),
        });
    }

    /// Indirect call through a function pointer in a GPR (e.g., returned by `dlsym`).
    pub fn call_reg(&mut self, reg: u8) {
        self.inst_count += 1;
        if reg >= 8 {
            self.code.push(0x41);
        }
        self.code.extend_from_slice(&[0xFF, 0xD0 | (reg & 7)]);
    }

    pub fn ret(&mut self) {
        self.inst_count += 1;
        self.code.push(0xC3);
    }

    pub fn syscall(&mut self) {
        self.inst_count += 1;
        self.code.extend_from_slice(&[0x0F, 0x05]);
    }

    pub fn finalize(
        self,
        text_va: u64,
        rodata_va: u64,
        got_va: u64,
    ) -> Result<FinalizedX64, String> {
        self.finalize_with_slots(text_va, rodata_va, |slot| got_va + (slot as u64) * 8)
    }

    /// Like `finalize`, with the address of the pointer to each import from `slot_va`.
    pub fn finalize_with_slots(
        mut self,
        text_va: u64,
        rodata_va: u64,
        slot_va: impl Fn(usize) -> u64,
    ) -> Result<FinalizedX64, String> {
        for f in self.fixups {
            let next_ip = text_va + f.next_ip_off as u64;
            let target_va = match f.kind {
                FixupKind::Rel32Label(lbl) => {
                    let off = self.labels[lbl.0].ok_or_else(|| {
                        format!("x86-64 unbound label `{}`", self.label_names[lbl.0])
                    })?;
                    text_va + off as u64
                }
                FixupKind::RipRodata(off) => rodata_va + off as u64,
                FixupKind::RipGot(slot) => slot_va(slot),
            };
            let delta = (target_va as i64) - (next_ip as i64);
            let d32 = i32::try_from(delta)
                .map_err(|_| format!("x86-64 disp32 overflow: {delta}"))?;
            self.code[f.disp_off..f.disp_off + 4].copy_from_slice(&d32.to_le_bytes());
        }
        Ok((self.code, self.rodata, self.imports))
    }

    /// Resolve intra-section `.text` branches/calls in place and return ELF64 `ET_REL`
    /// relocations for `.rodata` references and external GOT calls.
    pub fn finalize_object(mut self) -> Result<FinalizedX64Object, String> {
        let mut relocs = Vec::new();
        for f in self.fixups {
            let next_delta = (f.next_ip_off as i64) - (f.disp_off as i64);
            match f.kind {
                FixupKind::Rel32Label(lbl) => {
                    let off = self.labels[lbl.0].ok_or_else(|| {
                        format!("x86-64 unbound label `{}`", self.label_names[lbl.0])
                    })?;
                    let delta = (off as i64) - (f.next_ip_off as i64);
                    let d32 = i32::try_from(delta)
                        .map_err(|_| format!("x86-64 disp32 overflow: {delta}"))?;
                    self.code[f.disp_off..f.disp_off + 4].copy_from_slice(&d32.to_le_bytes());
                }
                FixupKind::RipRodata(rodata_off) => {
                    self.code[f.disp_off..f.disp_off + 4].copy_from_slice(&0i32.to_le_bytes());
                    relocs.push(X64ObjReloc {
                        byte_off: f.disp_off as u64,
                        kind: X64ObjRelocKind::Pc32Rodata { rodata_off, next_delta },
                    });
                }
                FixupKind::RipGot(import_idx) => {
                    self.code[f.disp_off..f.disp_off + 4].copy_from_slice(&0i32.to_le_bytes());
                    relocs.push(X64ObjReloc {
                        byte_off: f.disp_off as u64,
                        kind: X64ObjRelocKind::GotPcRelImport { import_idx, next_delta },
                    });
                }
            }
        }
        Ok((self.code, self.rodata, self.imports, relocs))
    }
}
