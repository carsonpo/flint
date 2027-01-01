//! ARM64 + NEON instruction encoder with label fixups and symbolic disassembly.

/// Condition codes for `B.cond`, `CSEL`, `CSET`, `FCSEL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Cond {
    Eq = 0b0000,
    Ne = 0b0001,
    Hs = 0b0010, // unsigned >=
    Lo = 0b0011, // unsigned <
    Mi = 0b0100, // negative / FP ordered <
    Pl = 0b0101, // positive or zero / FP unordered or >=
    Vs = 0b0110, // overflow / FP unordered
    Vc = 0b0111, // no overflow / FP ordered
    Hi = 0b1000, // unsigned > / FP unordered or >
    Ls = 0b1001, // unsigned <= / FP ordered <=
    Ge = 0b1010, // signed >= / FP ordered >=
    Lt = 0b1011, // signed < / FP unordered or <
    Gt = 0b1100, // signed > / FP ordered >
    Le = 0b1101, // signed <= / FP unordered or <=
}

impl Cond {
    pub fn name(self) -> &'static str {
        match self {
            Cond::Eq => "eq",
            Cond::Ne => "ne",
            Cond::Hs => "hs",
            Cond::Lo => "lo",
            Cond::Mi => "mi",
            Cond::Pl => "pl",
            Cond::Vs => "vs",
            Cond::Vc => "vc",
            Cond::Hi => "hi",
            Cond::Ls => "ls",
            Cond::Ge => "ge",
            Cond::Lt => "lt",
            Cond::Gt => "gt",
            Cond::Le => "le",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Label(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arm64ObjRelocKind {
    /// `bl sym` (`ARM64_RELOC_BRANCH26`)
    Branch26 { import_idx: usize },
    /// `adrp rd, rodata+off@PAGE` (`ARM64_RELOC_PAGE21`)
    Page21Rodata { rodata_off: usize },
    /// `add rd, rd, rodata+off@PAGEOFF` (`ARM64_RELOC_PAGEOFF12`)
    PageOff12Rodata { rodata_off: usize },
    /// `adrp rd, label@PAGE` (`ARM64_RELOC_PAGE21`)
    Page21Label { label_byte_off: usize },
    /// `add rd, rd, label@PAGEOFF` (`ARM64_RELOC_PAGEOFF12`)
    PageOff12Label { label_byte_off: usize },
    /// `adrp rd, sym@GOTPAGE` (`ARM64_RELOC_GOT_LOAD_PAGE21`)
    GotLoadPage21 { import_idx: usize },
    /// `ldr rd, [rd, sym@GOTPAGEOFF]` (`ARM64_RELOC_GOT_LOAD_PAGEOFF12`)
    GotLoadPageOff12 { import_idx: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arm64ObjReloc {
    pub byte_off: u32,
    pub kind: Arm64ObjRelocKind,
}

#[derive(Debug, Clone)]
enum FixupKind {
    B(Label),
    Bl(Label),
    BCond(Cond, Label),
    Cbz(u32, Label),
    Cbnz(u32, Label),
    Tbz(u32, u32, Label),
    Tbnz(u32, u32, Label),
    /// Patch ADRP + ADD pair to point to a symbol in `__TEXT,__const` at `rodata_off`.
    AdrpAddRodata { rd: u32, rodata_off: usize },
    /// Patch ADRP + LDR pair to point to GOT slot `slot_idx`.
    AdrpLdrGot { rd: u32, slot_idx: usize },
    /// Patch BL to GOT thunk `slot_idx`.
    BlGotThunk { slot_idx: usize },
    /// Patch ADRP + ADD pair to point to code label (e.g. thread entry function pointer).
    AdrpAddLabel { rd: u32, label: Label },
}

#[derive(Debug, Clone)]
struct Fixup {
    /// Word index in `code`.
    word_idx: usize,
    kind: FixupKind,
}

macro_rules! emit_asm {
    ($self:expr, $word:expr, $($arg:tt)*) => {{
        $self.code.push($word);
        if $self.record_asm {
            $self.lines.push(format!("  {}", format_args!($($arg)*)));
        }
    }};
}

#[derive(Debug, Clone)]
pub struct Asm {
    pub code: Vec<u32>,
    pub lines: Vec<String>,
    record_asm: bool,
    labels: Vec<Option<usize>>,
    label_names: Vec<String>,
    fixups: Vec<Fixup>,
    pub rodata: Vec<u8>,
    pub imports: Vec<String>,
    /// For Linux: imported names have no leading underscore, and C's calling convention is the
    /// standard AAPCS64 one.
    pub linux: bool,
    /// Named function symbols `(name, label)` emitted into Mach-O `LC_SYMTAB`.
    pub symbols: Vec<(String, Label)>,
}

impl Default for Asm {
    fn default() -> Self {
        Self::new()
    }
}

impl Asm {
    pub fn new() -> Self {
        Self::with_record_asm(true)
    }

    /// Fast encoder mode that skips formatting per-instruction disassembly strings.
    pub fn new_fast() -> Self {
        Self::with_record_asm(false)
    }

    pub fn with_record_asm(record_asm: bool) -> Self {
        Self {
            code: Vec::new(),
            lines: Vec::new(),
            record_asm,
            labels: Vec::new(),
            label_names: Vec::new(),
            fixups: Vec::new(),
            rodata: Vec::new(),
            imports: Vec::new(),
            linux: false,
            symbols: Vec::new(),
        }
    }

    pub fn add_symbol(&mut self, name: impl Into<String>, label: Label) {
        self.symbols.push((name.into(), label));
    }

    /// The byte offset of a bound label in the code.
    pub fn label_offset(&self, label: Label) -> Option<usize> {
        self.labels[label.0].map(|word| word * 4)
    }

    pub fn label_count(&self) -> usize {
        self.labels.len()
    }

    /// Create an isolated chunk assembler sharing the `0..global_labels` label namespace
    /// for parallel per-function emission.
    pub fn new_chunk(&self) -> Self {
        Self {
            code: Vec::new(),
            lines: Vec::new(),
            record_asm: self.record_asm,
            labels: vec![None; self.labels.len()],
            label_names: if self.record_asm {
                self.label_names.clone()
            } else {
                Vec::new()
            },
            fixups: Vec::new(),
            rodata: Vec::new(),
            imports: Vec::new(),
            linux: self.linux,
            symbols: Vec::new(),
        }
    }

    /// Merge a chunk created by `new_chunk` back into `self` in deterministic order.
    pub fn merge_chunk(&mut self, chunk: Asm, global_label_count: usize) {
        let word_base = self.code.len();
        let local_label_base = self.labels.len();
        self.code.extend_from_slice(&chunk.code);
        if self.record_asm {
            self.lines.extend(chunk.lines);
        }
        for id in 0..global_label_count {
            if let Some(pos) = chunk.labels[id] {
                self.labels[id] = Some(word_base + pos);
            }
        }
        for id in global_label_count..chunk.labels.len() {
            self.labels.push(chunk.labels[id].map(|p| word_base + p));
            if self.record_asm {
                if let Some(name) = chunk.label_names.get(id) {
                    self.label_names.push(name.clone());
                } else {
                    self.label_names.push(format!(".L{}", self.labels.len() - 1));
                }
            }
        }
        let import_remap: Vec<usize> = chunk
            .imports
            .iter()
            .map(|sym| self.intern_symbol(sym))
            .collect();
        let remap_lbl = |l: Label| -> Label {
            if l.0 < global_label_count {
                l
            } else {
                Label(local_label_base + (l.0 - global_label_count))
            }
        };
        self.fixups.reserve(chunk.fixups.len());
        for Fixup { word_idx, kind } in chunk.fixups {
            let mapped = match kind {
                FixupKind::B(l) => FixupKind::B(remap_lbl(l)),
                FixupKind::Bl(l) => FixupKind::Bl(remap_lbl(l)),
                FixupKind::BCond(c, l) => FixupKind::BCond(c, remap_lbl(l)),
                FixupKind::Cbz(r, l) => FixupKind::Cbz(r, remap_lbl(l)),
                FixupKind::Cbnz(r, l) => FixupKind::Cbnz(r, remap_lbl(l)),
                FixupKind::Tbz(r, b, l) => FixupKind::Tbz(r, b, remap_lbl(l)),
                FixupKind::Tbnz(r, b, l) => FixupKind::Tbnz(r, b, remap_lbl(l)),
                FixupKind::AdrpAddRodata { rd, rodata_off } => {
                    FixupKind::AdrpAddRodata { rd, rodata_off }
                }
                FixupKind::AdrpLdrGot { rd, slot_idx } => FixupKind::AdrpLdrGot {
                    rd,
                    slot_idx: import_remap[slot_idx],
                },
                FixupKind::BlGotThunk { slot_idx } => FixupKind::BlGotThunk {
                    slot_idx: import_remap[slot_idx],
                },
                FixupKind::AdrpAddLabel { rd, label } => FixupKind::AdrpAddLabel {
                    rd,
                    label: remap_lbl(label),
                },
            };
            self.fixups.push(Fixup {
                word_idx: word_base + word_idx,
                kind: mapped,
            });
        }
    }

    pub fn new_label(&mut self, name: impl Into<String>) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        if self.record_asm {
            self.label_names.push(name.into());
        }
        Label(id)
    }

    pub fn new_anon_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        if self.record_asm {
            self.label_names.push(format!(".L{id}"));
        }
        Label(id)
    }

    fn label_name(&self, label: Label) -> &str {
        self.label_names.get(label.0).map(|s| s.as_str()).unwrap_or(".L")
    }

    pub fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.code.len());
        if self.record_asm {
            self.lines.push(format!("{}:", self.label_name(label)));
        }
    }

    pub fn bind_at(&mut self, label: Label, word_pos: usize) {
        self.labels[label.0] = Some(word_pos);
    }

    pub fn push_bl_fixup(&mut self, word_idx: usize, lbl: Label) {
        self.fixups.push(Fixup { word_idx, kind: FixupKind::Bl(lbl) });
    }

    pub fn push_b_fixup(&mut self, word_idx: usize, lbl: Label) {
        self.fixups.push(Fixup { word_idx, kind: FixupKind::B(lbl) });
    }

    pub fn push_adrp_add_label_fixup(&mut self, word_idx: usize, rd: u32, label: Label) {
        self.fixups.push(Fixup {
            word_idx,
            kind: FixupKind::AdrpAddLabel { rd, label },
        });
    }

    pub fn push_adrp_add_rodata_fixup(&mut self, word_idx: usize, rd: u32, rodata_off: usize) {
        self.fixups.push(Fixup {
            word_idx,
            kind: FixupKind::AdrpAddRodata { rd, rodata_off },
        });
    }

    pub fn push_adrp_ldr_got_fixup(&mut self, word_idx: usize, rd: u32, slot_idx: usize) {
        self.fixups.push(Fixup {
            word_idx,
            kind: FixupKind::AdrpLdrGot { rd, slot_idx },
        });
    }

    pub fn push_bl_got_thunk_fixup(&mut self, word_idx: usize, slot_idx: usize) {
        self.fixups.push(Fixup {
            word_idx,
            kind: FixupKind::BlGotThunk { slot_idx },
        });
    }

    /// Resolve all internal branch fixups inside a single-function chunk assembler and extract
    /// a position-independent [`crate::inc_link::RelocArm64Fn`].
    pub fn into_reloc_fn(
        mut self,
        primary_name: String,
        primary_lbl: Label,
        global_label_names: &[String],
        rodata_off_to_idx: &std::collections::HashMap<usize, u32>,
    ) -> Result<crate::inc_link::RelocArm64Fn, String> {
        use crate::inc_link::{RelocArm64Fn, RelocExtFixup};
        let global_n = global_label_names.len();
        let mut extra_syms = Vec::new();
        for (id, pos_opt) in self.labels.iter().take(global_n).enumerate() {
            if id != primary_lbl.0 {
                if let Some(pos) = *pos_opt {
                    extra_syms.push((global_label_names[id].clone(), pos as u32));
                }
            }
        }

        let mut ext_fixups = Vec::new();
        let fixups = std::mem::take(&mut self.fixups);
        for f in fixups {
            match f.kind {
                FixupKind::B(lbl) => {
                    if lbl.0 >= global_n {
                        let target = self.labels[lbl.0]
                            .ok_or_else(|| format!("unbound local label `{}`", lbl.0))?;
                        let delta = (target as i64) - (f.word_idx as i64);
                        self.code[f.word_idx] = 0x1400_0000 | ((delta as u32) & 0x03FF_FFFF);
                    } else if let Some(target) = self.labels[lbl.0] {
                        let delta = (target as i64) - (f.word_idx as i64);
                        self.code[f.word_idx] = 0x1400_0000 | ((delta as u32) & 0x03FF_FFFF);
                    } else {
                        ext_fixups.push(RelocExtFixup::BSym {
                            word_idx: f.word_idx as u32,
                            sym: global_label_names[lbl.0].clone(),
                        });
                    }
                }
                FixupKind::Bl(lbl) => {
                    if lbl.0 >= global_n {
                        let target = self.labels[lbl.0]
                            .ok_or_else(|| format!("unbound local label `{}`", lbl.0))?;
                        let delta = (target as i64) - (f.word_idx as i64);
                        self.code[f.word_idx] = 0x9400_0000 | ((delta as u32) & 0x03FF_FFFF);
                    } else if let Some(target) = self.labels[lbl.0] {
                        let delta = (target as i64) - (f.word_idx as i64);
                        self.code[f.word_idx] = 0x9400_0000 | ((delta as u32) & 0x03FF_FFFF);
                    } else {
                        ext_fixups.push(RelocExtFixup::BlSym {
                            word_idx: f.word_idx as u32,
                            sym: global_label_names[lbl.0].clone(),
                        });
                    }
                }
                FixupKind::BCond(cond, lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("non-local BCond target `{}`", lbl.0))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] =
                        0x5400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (cond as u32);
                }
                FixupKind::Cbz(rt, lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("non-local Cbz target `{}`", lbl.0))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] =
                        0xB400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt & 31);
                }
                FixupKind::Cbnz(rt, lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("non-local Cbnz target `{}`", lbl.0))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] =
                        0xB500_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt & 31);
                }
                FixupKind::Tbz(rt, bit, lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("non-local Tbz target `{}`", lbl.0))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    let b5 = (bit >> 5) & 1;
                    let b40 = bit & 31;
                    self.code[f.word_idx] = 0x3600_0000
                        | (b5 << 31)
                        | (b40 << 19)
                        | (((delta as u32) & 0x3FFF) << 5)
                        | (rt & 31);
                }
                FixupKind::Tbnz(rt, bit, lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("non-local Tbnz target `{}`", lbl.0))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    let b5 = (bit >> 5) & 1;
                    let b40 = bit & 31;
                    self.code[f.word_idx] = 0x3700_0000
                        | (b5 << 31)
                        | (b40 << 19)
                        | (((delta as u32) & 0x3FFF) << 5)
                        | (rt & 31);
                }
                FixupKind::AdrpAddRodata { rd, rodata_off } => {
                    let &rodata_idx = rodata_off_to_idx
                        .get(&rodata_off)
                        .ok_or_else(|| format!("unknown rodata offset {rodata_off}"))?;
                    ext_fixups.push(RelocExtFixup::AdrpAddRodata {
                        word_idx: f.word_idx as u32,
                        rd: rd as u8,
                        rodata_idx,
                    });
                }
                FixupKind::AdrpAddLabel { rd, label } => {
                    if label.0 >= global_n {
                        return Err("local AdrpAddLabel not supported in reloc fn".to_string());
                    }
                    ext_fixups.push(RelocExtFixup::AdrpAddSym {
                        word_idx: f.word_idx as u32,
                        rd: rd as u8,
                        sym: global_label_names[label.0].clone(),
                    });
                }
                FixupKind::AdrpLdrGot { rd, slot_idx } => {
                    ext_fixups.push(RelocExtFixup::AdrpLdrGot {
                        word_idx: f.word_idx as u32,
                        rd: rd as u8,
                        import_sym: self.imports[slot_idx].clone(),
                    });
                }
                FixupKind::BlGotThunk { slot_idx } => {
                    ext_fixups.push(RelocExtFixup::BlGotThunk {
                        word_idx: f.word_idx as u32,
                        import_sym: self.imports[slot_idx].clone(),
                    });
                }
            }
        }
        Ok(RelocArm64Fn {
            name: primary_name,
            extra_syms,
            code: self.code,
            fixups: ext_fixups,
        })
    }

    pub fn label_byte_offset(&self, label: Label) -> Option<usize> {
        self.labels[label.0].map(|w| w * 4)
    }

    pub fn add_rodata(&mut self, bytes: &[u8]) -> usize {
        // Align to 8 bytes
        while self.rodata.len() % 8 != 0 {
            self.rodata.push(0);
        }
        let off = self.rodata.len();
        self.rodata.extend_from_slice(bytes);
        off
    }

    /// The GOT slot of `sym`, a Mach-O name (`_malloc`): an ELF one goes without the underscore.
    pub fn intern_import(&mut self, sym: &str) -> usize {
        let sym = if self.linux { sym.strip_prefix('_').unwrap_or(sym) } else { sym };
        self.intern_symbol(sym)
    }

    fn intern_symbol(&mut self, sym: &str) -> usize {
        if let Some(pos) = self.imports.iter().position(|s| s == sym) {
            return pos;
        }
        let idx = self.imports.len();
        self.imports.push(sym.to_string());
        idx
    }

    // ---- Scalar move / immediate ----

    pub fn movz(&mut self, rd: u32, imm16: u16, shift: u32) {
        debug_assert!(shift % 16 == 0 && shift < 64);
        let hw = shift / 16;
        let w = 0xD280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31);
        emit_asm!(self, w, "movz x{rd}, #{imm16}, lsl #{shift}");
    }

    pub fn movk(&mut self, rd: u32, imm16: u16, shift: u32) {
        debug_assert!(shift % 16 == 0 && shift < 64);
        let hw = shift / 16;
        let w = 0xF280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31);
        emit_asm!(self, w, "movk x{rd}, #{imm16}, lsl #{shift}");
    }

    pub fn mov_imm64(&mut self, rd: u32, val: u64) {
        let p0 = (val & 0xFFFF) as u16;
        let p1 = ((val >> 16) & 0xFFFF) as u16;
        let p2 = ((val >> 32) & 0xFFFF) as u16;
        let p3 = ((val >> 48) & 0xFFFF) as u16;
        self.movz(rd, p0, 0);
        if p1 != 0 {
            self.movk(rd, p1, 16);
        }
        if p2 != 0 {
            self.movk(rd, p2, 32);
        }
        if p3 != 0 {
            self.movk(rd, p3, 48);
        }
    }

    pub fn mov_reg(&mut self, rd: u32, rm: u32) {
        if rd == rm {
            return;
        }
        let w = 0xAA00_03E0 | ((rm & 31) << 16) | (rd & 31);
        emit_asm!(self, w, "mov x{rd}, x{rm}");
    }

    /// Zero-extend low 32 bits of `xm` into `xd` (`mov wd, wm`).
    pub fn mov_w32(&mut self, rd: u32, rm: u32) {
        let w = 0x2A00_03E0 | ((rm & 31) << 16) | (rd & 31);
        emit_asm!(self, w, "mov w{rd}, w{rm}");
    }

    pub fn eor_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0xCA00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "eor x{rd}, x{rn}, x{rm}");
    }

    pub fn and_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x8A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "and x{rd}, x{rn}, x{rm}");
    }

    pub fn orr_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0xAA00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "orr x{rd}, x{rn}, x{rm}");
    }

    pub fn lslv(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x9AC0_2000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "lsl x{rd}, x{rn}, x{rm}");
    }

    pub fn lsrv(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x9AC0_2400 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "lsr x{rd}, x{rn}, x{rm}");
    }

    pub fn asrv(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x9AC0_2800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "asr x{rd}, x{rn}, x{rm}");
    }

    pub fn ldrh_reg_lsl1(&mut self, rt: u32, rn: u32, rm: u32) {
        let w = 0x7860_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "ldrh w{rt}, [x{rn}, x{rm}, lsl #1]");
    }

    pub fn strh_reg_lsl1(&mut self, rt: u32, rn: u32, rm: u32) {
        let w = 0x7820_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "strh w{rt}, [x{rn}, x{rm}, lsl #1]");
    }

    pub fn ldr_u32_reg_lsl2(&mut self, rt: u32, rn: u32, rm: u32) {
        let w = 0xB860_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "ldr w{rt}, [x{rn}, x{rm}, lsl #2]");
    }

    pub fn str_u32_reg_lsl2(&mut self, rt: u32, rn: u32, rm: u32) {
        let w = 0xB820_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "str w{rt}, [x{rn}, x{rm}, lsl #2]");
    }

    pub fn mov_sp(&mut self, rd: u32, rn: u32) {
        let w = 0x9100_0000 | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(
            self,
            w,
            "mov {}, {}",
            if rd == 31 { "sp".to_string() } else { format!("x{rd}") },
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    // ---- Scalar ALU ----

    pub fn add_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        let w = 0x9100_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(
            self,
            w,
            "add {}, {}, #{imm12}",
            if rd == 31 { "sp".to_string() } else { format!("x{rd}") },
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn sub_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        let w = 0xD100_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(
            self,
            w,
            "sub {}, {}, #{imm12}",
            if rd == 31 { "sp".to_string() } else { format!("x{rd}") },
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn subs_imm(&mut self, rd: u32, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        let w = 0xF100_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "subs x{rd}, x{rn}, #{imm12}");
    }

    pub fn cmp_imm(&mut self, rn: u32, imm12: u32) {
        debug_assert!(imm12 < 4096);
        let w = 0xF100_0000 | (imm12 << 10) | ((rn & 31) << 5) | 31;
        emit_asm!(self, w, "cmp x{rn}, #{imm12}");
    }

    pub fn add_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x8B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "add x{rd}, x{rn}, x{rm}");
    }

    pub fn add_reg_lsl(&mut self, rd: u32, rn: u32, rm: u32, shift: u32) {
        debug_assert!(shift < 64);
        let w = 0x8B00_0000 | ((rm & 31) << 16) | ((shift & 63) << 10) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "add x{rd}, x{rn}, x{rm}, lsl #{shift}");
    }

    pub fn sub_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0xCB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "sub x{rd}, x{rn}, x{rm}");
    }

    pub fn sub_reg_lsl(&mut self, rd: u32, rn: u32, rm: u32, shift: u32) {
        debug_assert!(shift < 64);
        let w = 0xCB00_0000 | ((rm & 31) << 16) | ((shift & 63) << 10) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "sub x{rd}, x{rn}, x{rm}, lsl #{shift}");
    }

    pub fn cmp_reg(&mut self, rn: u32, rm: u32) {
        let w = 0xEB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | 31;
        emit_asm!(self, w, "cmp x{rn}, x{rm}");
    }

    pub fn mul(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x9B00_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "mul x{rd}, x{rn}, x{rm}");
    }

    pub fn umulh(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x9BC0_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "umulh x{rd}, x{rn}, x{rm}");
    }

    pub fn udiv(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x9AC0_0800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "udiv x{rd}, x{rn}, x{rm}");
    }

    pub fn sdiv(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x9AC0_0C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "sdiv x{rd}, x{rn}, x{rm}");
    }

    pub fn msub(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
        let w = 0x9B00_8000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "msub x{rd}, x{rn}, x{rm}, x{ra}");
    }

    pub fn madd(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
        let w = 0x9B00_0000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "madd x{rd}, x{rn}, x{rm}, x{ra}");
    }

    pub fn lsr_imm(&mut self, rd: u32, rn: u32, shift: u32) {
        debug_assert!(shift < 64);
        let w = 0xD340_FC00 | (shift << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "lsr x{rd}, x{rn}, #{shift}");
    }

    pub fn asr_imm(&mut self, rd: u32, rn: u32, shift: u32) {
        debug_assert!(shift < 64);
        let w = 0x9340_FC00 | (shift << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "asr x{rd}, x{rn}, #{shift}");
    }

    pub fn lsl_imm(&mut self, rd: u32, rn: u32, shift: u32) {
        debug_assert!(shift > 0 && shift < 64);
        let immr = (64 - shift) & 63;
        let imms = 63 - shift;
        let w = 0xD340_0000 | (immr << 16) | (imms << 10) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "lsl x{rd}, x{rn}, #{shift}");
    }

    /// 64-bit rotate right by immediate (`ROR Xd, Xn, #shift` == `EXTR Xd, Xn, Xn, #shift`).
    pub fn ror_imm(&mut self, rd: u32, rn: u32, shift: u32) {
        debug_assert!(shift > 0 && shift < 64);
        let w = 0x93C0_0000 | ((rn & 31) << 16) | (shift << 10) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "ror x{rd}, x{rn}, #{shift}");
    }

    /// 64-bit `AND Xd, Xn, #((1 << width_bits) - 1)` using ARM64 logical bitmask immediate.
    pub fn and_imm_mask(&mut self, rd: u32, rn: u32, width_bits: u32) {
        debug_assert!((1..=63).contains(&width_bits));
        let imms = width_bits - 1;
        let w = 0x9240_0000 | (imms << 10) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "and x{rd}, x{rn}, #{:#x}", (1u64 << width_bits) - 1);
    }

    pub fn csel(&mut self, rd: u32, rn: u32, rm: u32, cond: Cond) {
        let w = 0x9A80_0000
            | ((rm & 31) << 16)
            | ((cond as u32) << 12)
            | ((rn & 31) << 5)
            | (rd & 31);
        emit_asm!(self, w, "csel x{rd}, x{rn}, x{rm}, {}", cond.name());
    }

    pub fn cset(&mut self, rd: u32, cond: Cond) {
        let inv = (cond as u32) ^ 1;
        let w = 0x9A9F_07E0 | (inv << 12) | (rd & 31);
        emit_asm!(self, w, "cset x{rd}, {}", cond.name());
    }

    // ---- Memory ----

    pub fn ldr_u64(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 8 == 0 && (byte_off / 8) < 4096);
        let imm12 = byte_off / 8;
        let w = 0xF940_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(
            self,
            w,
            "ldr x{rt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn str_u64(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 8 == 0 && (byte_off / 8) < 4096);
        let imm12 = byte_off / 8;
        let w = 0xF900_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(
            self,
            w,
            "str x{rt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn ldr_u32(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 4 == 0 && (byte_off / 4) < 4096);
        let imm12 = byte_off / 4;
        let w = 0xB940_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(
            self,
            w,
            "ldr w{rt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn str_u32(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 4 == 0 && (byte_off / 4) < 4096);
        let imm12 = byte_off / 4;
        let w = 0xB900_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(
            self,
            w,
            "str w{rt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn ldrb_imm(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off < 4096);
        let w = 0x3940_0000 | (byte_off << 10) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(
            self,
            w,
            "ldrb w{rt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn ldrh_imm(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 2 == 0 && (byte_off / 2) < 4096);
        let imm12 = byte_off / 2;
        let w = 0x7940_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(
            self,
            w,
            "ldrh w{rt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn strh_imm(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 2 == 0 && (byte_off / 2) < 4096);
        let imm12 = byte_off / 2;
        let w = 0x7900_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(
            self,
            w,
            "strh w{rt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn strb_imm(&mut self, rt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off < 4096);
        let w = 0x3900_0000 | (byte_off << 10) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(
            self,
            w,
            "strb w{rt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn strb_reg(&mut self, rt: u32, rn: u32, rm: u32) {
        let w = 0x3820_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "strb w{rt}, [x{rn}, x{rm}]");
    }

    pub fn ldrb_reg(&mut self, rt: u32, rn: u32, rm: u32) {
        let w = 0x3860_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "ldrb w{rt}, [x{rn}, x{rm}]");
    }

    pub fn ldr_u64_reg_lsl3(&mut self, rt: u32, rn: u32, rm: u32) {
        let w = 0xF860_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "ldr x{rt}, [x{rn}, x{rm}, lsl #3]");
    }

    pub fn str_u64_reg_lsl3(&mut self, rt: u32, rn: u32, rm: u32) {
        let w = 0xF820_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "str x{rt}, [x{rn}, x{rm}, lsl #3]");
    }

    pub fn stp_pre(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 8 == 0 && (-512..=504).contains(&byte_off));
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        let w = 0xA980_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31);
        emit_asm!(
            self,
            w,
            "stp x{rt1}, x{rt2}, [{}, #{byte_off}]!",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn ldp_post(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 8 == 0 && (-512..=504).contains(&byte_off));
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        let w = 0xA8C0_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31);
        emit_asm!(
            self,
            w,
            "ldp x{rt1}, x{rt2}, [{}], #{byte_off}",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn stp_off(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 8 == 0 && (-512..=504).contains(&byte_off));
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        let w = 0xA900_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31);
        emit_asm!(
            self,
            w,
            "stp x{rt1}, x{rt2}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn ldp_off(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 8 == 0 && (-512..=504).contains(&byte_off));
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        let w = 0xA940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31);
        emit_asm!(
            self,
            w,
            "ldp x{rt1}, x{rt2}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    // ---- NEON 128-bit SIMD ----

    pub fn ldr_q_imm(&mut self, vt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 16 == 0 && (byte_off / 16) < 4096);
        let imm12 = byte_off / 16;
        let w = 0x3DC0_0000 | (imm12 << 10) | ((rn & 31) << 5) | (vt & 31);
        emit_asm!(
            self,
            w,
            "ldr q{vt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn str_q_imm(&mut self, vt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 16 == 0 && (byte_off / 16) < 4096);
        let imm12 = byte_off / 16;
        let w = 0x3D80_0000 | (imm12 << 10) | ((rn & 31) << 5) | (vt & 31);
        emit_asm!(
            self,
            w,
            "str q{vt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn ldr_q_reg(&mut self, vt: u32, rn: u32, rm: u32) {
        let w = 0x3CE0_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (vt & 31);
        emit_asm!(self, w, "ldr q{vt}, [x{rn}, x{rm}]");
    }

    pub fn ldp_q_post(&mut self, vt1: u32, vt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 16 == 0 && (-1024..=1008).contains(&byte_off));
        let imm7 = ((byte_off / 16) as u32) & 0x7F;
        let w = 0xACC0_0000 | (imm7 << 15) | ((vt2 & 31) << 10) | ((rn & 31) << 5) | (vt1 & 31);
        emit_asm!(self, w, "ldp q{vt1}, q{vt2}, [x{rn}], #{byte_off}");
    }

    pub fn dup_16b_gpr(&mut self, vd: u32, rn: u32) {
        let w = 0x4E01_0C00 | ((rn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "dup.16b v{vd}, w{rn}");
    }

    pub fn movi_16b_zero(&mut self, vd: u32) {
        let w = 0x4F00_E400 | (vd & 31);
        emit_asm!(self, w, "movi.16b v{vd}, #0");
    }

    pub fn cmeq_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E20_8C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "cmeq.16b v{vd}, v{vn}, v{vm}");
    }

    pub fn sub_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E20_8400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "sub.16b v{vd}, v{vn}, v{vm}");
    }

    pub fn add_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E20_8400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "add.16b v{vd}, v{vn}, v{vm}");
    }

    /// Unsigned halving add `(vn + vm) >> 1` (truncating, PNG Average filter exact!).
    pub fn uhadd_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E20_0400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "uhadd.16b v{vd}, v{vn}, v{vm}");
    }

    /// Bitwise OR across 16 bytes (`orr.16b vd, vn, vm`).
    pub fn orr_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4EA0_1C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "orr.16b v{vd}, v{vn}, v{vm}");
    }

    /// Unsigned max across all 16 byte lanes (`umaxv b_d, v_n.16b`).
    pub fn umaxv_16b(&mut self, vd: u32, vn: u32) {
        let w = 0x6E30_A800 | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "umaxv b{vd}, v{vn}.16b");
    }

    /// Extract lane 0 byte to 32-bit GPR (zero-extended to 64-bit `xd`): `umov w_d, v_n.b[0]`.
    pub fn umov_b0(&mut self, rd: u32, vn: u32) {
        let w = 0x0E01_3C00 | ((vn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "umov w{rd}, v{vn}.b[0]");
    }

    /// Shift each byte right by 7 (maps 0xFF -> 1, 0x00 -> 0).
    pub fn ushr_16b_7(&mut self, vd: u32, vn: u32) {
        // immh=0001, immb=001 (16 - 7 = 9 = 0b0001001)
        let w = 0x6F09_0400 | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "ushr.16b v{vd}, v{vn}, #7");
    }

    /// Unsigned sum across all 16 bytes into 16-bit lane `h{vd}`.
    pub fn uaddlv_16b(&mut self, vd: u32, vn: u32) {
        let w = 0x6E30_3800 | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "uaddlv h{vd}, v{vn}.16b");
    }

    /// Move 16-bit lane `h[0]` of `vn` into zero-extended `w{rd}` / `x{rd}`.
    pub fn umov_h0(&mut self, rd: u32, vn: u32) {
        let w = 0x0E02_3C00 | ((vn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "umov w{rd}, v{vn}.h[0]");
    }

    // ---- Scalar IEEE-754 Floating-Point (f32 `s` / f64 `d`) ----

    /// Bitcast GPR `w{wn}` -> FP `s{sd}` (`fmov s{sd}, w{wn}`).
    pub fn fmov_s_w(&mut self, sd: u32, wn: u32) {
        let w = 0x1E27_0000 | ((wn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fmov s{sd}, w{wn}");
    }

    /// Bitcast FP `s{sn}` -> zero-extended GPR `w{wd}` (`fmov w{wd}, s{sn}`).
    pub fn fmov_w_s(&mut self, wd: u32, sn: u32) {
        let w = 0x1E26_0000 | ((sn & 31) << 5) | (wd & 31);
        emit_asm!(self, w, "fmov w{wd}, s{sn}");
    }

    /// Bitcast GPR `x{xn}` -> FP `d{dd}` (`fmov d{dd}, x{xn}`).
    pub fn fmov_d_x(&mut self, dd: u32, xn: u32) {
        let w = 0x9E67_0000 | ((xn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fmov d{dd}, x{xn}");
    }

    /// Bitcast FP `d{dn}` -> GPR `x{xd}` (`fmov x{xd}, d{dn}`).
    pub fn fmov_x_d(&mut self, xd: u32, dn: u32) {
        let w = 0x9E66_0000 | ((dn & 31) << 5) | (xd & 31);
        emit_asm!(self, w, "fmov x{xd}, d{dn}");
    }

    pub fn fmov_s(&mut self, sd: u32, sn: u32) {
        if sd == sn {
            return;
        }
        let w = 0x1E20_4000 | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fmov s{sd}, s{sn}");
    }

    pub fn fmov_d(&mut self, dd: u32, dn: u32) {
        if dd == dn {
            return;
        }
        let w = 0x1E60_4000 | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fmov d{dd}, d{dn}");
    }

    pub fn fadd_s(&mut self, sd: u32, sn: u32, sm: u32) {
        let w = 0x1E20_2800 | ((sm & 31) << 16) | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fadd s{sd}, s{sn}, s{sm}");
    }

    pub fn fsub_s(&mut self, sd: u32, sn: u32, sm: u32) {
        let w = 0x1E20_3800 | ((sm & 31) << 16) | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fsub s{sd}, s{sn}, s{sm}");
    }

    pub fn fmul_s(&mut self, sd: u32, sn: u32, sm: u32) {
        let w = 0x1E20_0800 | ((sm & 31) << 16) | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fmul s{sd}, s{sn}, s{sm}");
    }

    pub fn fdiv_s(&mut self, sd: u32, sn: u32, sm: u32) {
        let w = 0x1E20_1800 | ((sm & 31) << 16) | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fdiv s{sd}, s{sn}, s{sm}");
    }

    pub fn fminnm_s(&mut self, sd: u32, sn: u32, sm: u32) {
        let w = 0x1E20_7800 | ((sm & 31) << 16) | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fminnm s{sd}, s{sn}, s{sm}");
    }

    pub fn fmaxnm_s(&mut self, sd: u32, sn: u32, sm: u32) {
        let w = 0x1E20_6800 | ((sm & 31) << 16) | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fmaxnm s{sd}, s{sn}, s{sm}");
    }

    pub fn fadd_d(&mut self, dd: u32, dn: u32, dm: u32) {
        let w = 0x1E60_2800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fadd d{dd}, d{dn}, d{dm}");
    }

    pub fn fsub_d(&mut self, dd: u32, dn: u32, dm: u32) {
        let w = 0x1E60_3800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fsub d{dd}, d{dn}, d{dm}");
    }

    pub fn fmul_d(&mut self, dd: u32, dn: u32, dm: u32) {
        let w = 0x1E60_0800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fmul d{dd}, d{dn}, d{dm}");
    }

    pub fn fdiv_d(&mut self, dd: u32, dn: u32, dm: u32) {
        let w = 0x1E60_1800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fdiv d{dd}, d{dn}, d{dm}");
    }

    pub fn fminnm_d(&mut self, dd: u32, dn: u32, dm: u32) {
        let w = 0x1E60_7800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fminnm d{dd}, d{dn}, d{dm}");
    }

    pub fn fmaxnm_d(&mut self, dd: u32, dn: u32, dm: u32) {
        let w = 0x1E60_6800 | ((dm & 31) << 16) | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fmaxnm d{dd}, d{dn}, d{dm}");
    }

    /// Fused multiply-add: `s{sd} = s{sn} * s{sm} + s{sa}`.
    pub fn fmadd_s(&mut self, sd: u32, sn: u32, sm: u32, sa: u32) {
        let w = 0x1F00_0000
            | ((sm & 31) << 16)
            | ((sa & 31) << 10)
            | ((sn & 31) << 5)
            | (sd & 31);
        emit_asm!(self, w, "fmadd s{sd}, s{sn}, s{sm}, s{sa}");
    }

    /// Fused multiply-add: `d{dd} = d{dn} * d{dm} + d{da}`.
    pub fn fmadd_d(&mut self, dd: u32, dn: u32, dm: u32, da: u32) {
        let w = 0x1F40_0000
            | ((dm & 31) << 16)
            | ((da & 31) << 10)
            | ((dn & 31) << 5)
            | (dd & 31);
        emit_asm!(self, w, "fmadd d{dd}, d{dn}, d{dm}, d{da}");
    }

    pub fn fabs_s(&mut self, sd: u32, sn: u32) {
        let w = 0x1E20_C000 | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fabs s{sd}, s{sn}");
    }

    pub fn fneg_s(&mut self, sd: u32, sn: u32) {
        let w = 0x1E21_4000 | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fneg s{sd}, s{sn}");
    }

    pub fn fsqrt_s(&mut self, sd: u32, sn: u32) {
        let w = 0x1E21_C000 | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fsqrt s{sd}, s{sn}");
    }

    pub fn fabs_d(&mut self, dd: u32, dn: u32) {
        let w = 0x1E60_C000 | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fabs d{dd}, d{dn}");
    }

    pub fn fneg_d(&mut self, dd: u32, dn: u32) {
        let w = 0x1E61_4000 | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fneg d{dd}, d{dn}");
    }

    pub fn fsqrt_d(&mut self, dd: u32, dn: u32) {
        let w = 0x1E61_C000 | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fsqrt d{dd}, d{dn}");
    }

    pub fn frintn_s(&mut self, sd: u32, sn: u32) {
        let w = 0x1E24_4000 | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "frintn s{sd}, s{sn}");
    }

    pub fn frintp_s(&mut self, sd: u32, sn: u32) {
        let w = 0x1E24_C000 | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "frintp s{sd}, s{sn}");
    }

    pub fn frintm_s(&mut self, sd: u32, sn: u32) {
        let w = 0x1E25_4000 | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "frintm s{sd}, s{sn}");
    }

    pub fn frintz_s(&mut self, sd: u32, sn: u32) {
        let w = 0x1E25_C000 | ((sn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "frintz s{sd}, s{sn}");
    }

    pub fn frintn_d(&mut self, dd: u32, dn: u32) {
        let w = 0x1E64_4000 | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "frintn d{dd}, d{dn}");
    }

    pub fn frintp_d(&mut self, dd: u32, dn: u32) {
        let w = 0x1E64_C000 | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "frintp d{dd}, d{dn}");
    }

    pub fn frintm_d(&mut self, dd: u32, dn: u32) {
        let w = 0x1E65_4000 | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "frintm d{dd}, d{dn}");
    }

    pub fn frintz_d(&mut self, dd: u32, dn: u32) {
        let w = 0x1E65_C000 | ((dn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "frintz d{dd}, d{dn}");
    }

    pub fn fcmp_s(&mut self, sn: u32, sm: u32) {
        let w = 0x1E20_2000 | ((sm & 31) << 16) | ((sn & 31) << 5);
        emit_asm!(self, w, "fcmp s{sn}, s{sm}");
    }

    pub fn fcmp_d(&mut self, dn: u32, dm: u32) {
        let w = 0x1E60_2000 | ((dm & 31) << 16) | ((dn & 31) << 5);
        emit_asm!(self, w, "fcmp d{dn}, d{dm}");
    }

    pub fn fcsel_s(&mut self, sd: u32, sn: u32, sm: u32, cond: Cond) {
        let w = 0x1E20_0C00
            | ((sm & 31) << 16)
            | ((cond as u32) << 12)
            | ((sn & 31) << 5)
            | (sd & 31);
        emit_asm!(self, w, "fcsel s{sd}, s{sn}, s{sm}, {}", cond.name());
    }

    pub fn fcsel_d(&mut self, dd: u32, dn: u32, dm: u32, cond: Cond) {
        let w = 0x1E60_0C00
            | ((dm & 31) << 16)
            | ((cond as u32) << 12)
            | ((dn & 31) << 5)
            | (dd & 31);
        emit_asm!(self, w, "fcsel d{dd}, d{dn}, d{dm}, {}", cond.name());
    }

    // ---- Scalar FP Conversions ----

    pub fn fcvt_d_s(&mut self, dd: u32, sn: u32) {
        let w = 0x1E22_C000 | ((sn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "fcvt d{dd}, s{sn}");
    }

    pub fn fcvt_s_d(&mut self, sd: u32, dn: u32) {
        let w = 0x1E62_4000 | ((dn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "fcvt s{sd}, d{dn}");
    }

    pub fn ucvtf_s_x(&mut self, sd: u32, xn: u32) {
        let w = 0x9E23_0000 | ((xn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "ucvtf s{sd}, x{xn}");
    }

    pub fn ucvtf_d_x(&mut self, dd: u32, xn: u32) {
        let w = 0x9E63_0000 | ((xn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "ucvtf d{dd}, x{xn}");
    }

    pub fn scvtf_s_x(&mut self, sd: u32, xn: u32) {
        let w = 0x9E22_0000 | ((xn & 31) << 5) | (sd & 31);
        emit_asm!(self, w, "scvtf s{sd}, x{xn}");
    }

    pub fn scvtf_d_x(&mut self, dd: u32, xn: u32) {
        let w = 0x9E62_0000 | ((xn & 31) << 5) | (dd & 31);
        emit_asm!(self, w, "scvtf d{dd}, x{xn}");
    }

    pub fn fcvtzu_x_s(&mut self, xd: u32, sn: u32) {
        let w = 0x9E39_0000 | ((sn & 31) << 5) | (xd & 31);
        emit_asm!(self, w, "fcvtzu x{xd}, s{sn}");
    }

    pub fn fcvtzu_x_d(&mut self, xd: u32, dn: u32) {
        let w = 0x9E79_0000 | ((dn & 31) << 5) | (xd & 31);
        emit_asm!(self, w, "fcvtzu x{xd}, d{dn}");
    }

    pub fn fcvtzs_x_s(&mut self, xd: u32, sn: u32) {
        let w = 0x9E38_0000 | ((sn & 31) << 5) | (xd & 31);
        emit_asm!(self, w, "fcvtzs x{xd}, s{sn}");
    }

    pub fn fcvtzs_x_d(&mut self, xd: u32, dn: u32) {
        let w = 0x9E78_0000 | ((dn & 31) << 5) | (xd & 31);
        emit_asm!(self, w, "fcvtzs x{xd}, d{dn}");
    }

    // ---- Scalar FP Memory ----

    pub fn ldr_s_imm(&mut self, st: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 4 == 0 && (byte_off / 4) < 4096);
        let imm12 = byte_off / 4;
        let w = 0xBD40_0000 | (imm12 << 10) | ((rn & 31) << 5) | (st & 31);
        emit_asm!(
            self,
            w,
            "ldr s{st}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn str_s_imm(&mut self, st: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 4 == 0 && (byte_off / 4) < 4096);
        let imm12 = byte_off / 4;
        let w = 0xBD00_0000 | (imm12 << 10) | ((rn & 31) << 5) | (st & 31);
        emit_asm!(
            self,
            w,
            "str s{st}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn ldr_d_imm(&mut self, dt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 8 == 0 && (byte_off / 8) < 4096);
        let imm12 = byte_off / 8;
        let w = 0xFD40_0000 | (imm12 << 10) | ((rn & 31) << 5) | (dt & 31);
        emit_asm!(
            self,
            w,
            "ldr d{dt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn str_d_imm(&mut self, dt: u32, rn: u32, byte_off: u32) {
        debug_assert!(byte_off % 8 == 0 && (byte_off / 8) < 4096);
        let imm12 = byte_off / 8;
        let w = 0xFD00_0000 | (imm12 << 10) | ((rn & 31) << 5) | (dt & 31);
        emit_asm!(
            self,
            w,
            "str d{dt}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn stp_d_off(&mut self, dt1: u32, dt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 8 == 0 && (-512..=504).contains(&byte_off));
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        let w = 0x6D00_0000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt1 & 31);
        emit_asm!(
            self,
            w,
            "stp d{dt1}, d{dt2}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn ldp_d_off(&mut self, dt1: u32, dt2: u32, rn: u32, byte_off: i32) {
        debug_assert!(byte_off % 8 == 0 && (-512..=504).contains(&byte_off));
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        let w = 0x6D40_0000 | (imm7 << 15) | ((dt2 & 31) << 10) | ((rn & 31) << 5) | (dt1 & 31);
        emit_asm!(
            self,
            w,
            "ldp d{dt1}, d{dt2}, [{}, #{byte_off}]",
            if rn == 31 { "sp".to_string() } else { format!("x{rn}") }
        );
    }

    pub fn ldr_s_reg_lsl2(&mut self, st: u32, rn: u32, rm: u32) {
        let w = 0xBC60_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (st & 31);
        emit_asm!(self, w, "ldr s{st}, [x{rn}, x{rm}, lsl #2]");
    }

    pub fn str_s_reg_lsl2(&mut self, st: u32, rn: u32, rm: u32) {
        let w = 0xBC20_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (st & 31);
        emit_asm!(self, w, "str s{st}, [x{rn}, x{rm}, lsl #2]");
    }

    pub fn ldr_d_reg_lsl3(&mut self, dt: u32, rn: u32, rm: u32) {
        let w = 0xFC60_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (dt & 31);
        emit_asm!(self, w, "ldr d{dt}, [x{rn}, x{rm}, lsl #3]");
    }

    pub fn str_d_reg_lsl3(&mut self, dt: u32, rn: u32, rm: u32) {
        let w = 0xFC20_7800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (dt & 31);
        emit_asm!(self, w, "str d{dt}, [x{rn}, x{rm}, lsl #3]");
    }

    // ---- NEON f32x4 SIMD (128-bit v/q registers) ----

    /// Duplicate `v{vn}.s[0]` across all 4 lanes of `v{vd}.4s`.
    pub fn dup_4s_lane0(&mut self, vd: u32, vn: u32) {
        let w = 0x4E04_0400 | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "dup.4s v{vd}, v{vn}[0]");
    }

    pub fn fadd_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E20_D400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fadd.4s v{vd}, v{vn}, v{vm}");
    }

    pub fn fsub_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4EA0_D400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fsub.4s v{vd}, v{vn}, v{vm}");
    }

    pub fn fmul_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E20_DC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fmul.4s v{vd}, v{vn}, v{vm}");
    }

    pub fn fdiv_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E20_FC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fdiv.4s v{vd}, v{vn}, v{vm}");
    }

    pub fn fminnm_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4EA0_C400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fminnm.4s v{vd}, v{vn}, v{vm}");
    }

    pub fn fmaxnm_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E20_C400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fmaxnm.4s v{vd}, v{vn}, v{vm}");
    }

    /// Vector fused multiply-add: `v{vd}.4s += v{vn}.4s * v{vm}.4s`.
    pub fn fmla_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E20_CC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fmla.4s v{vd}, v{vn}, v{vm}");
    }

    /// Pairwise add of f32x4 lanes: `faddp.4s v{vd}, v{vn}, v{vm}`.
    pub fn faddp_4s(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E20_D400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "faddp.4s v{vd}, v{vn}, v{vm}");
    }

    // ---- NEON f64x2 & bitmask helpers (128-bit v/q registers) ----

    /// Duplicate `v{vn}.d[0]` across both lanes of `v{vd}.2d`.
    pub fn dup_2d_lane0(&mut self, vd: u32, vn: u32) {
        let w = 0x4E08_0400 | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "dup.2d v{vd}, v{vn}[0]");
    }

    /// Duplicate GPR `x{rn}` across both 64-bit lanes of `v{vd}.2d`.
    pub fn dup_2d_gpr(&mut self, vd: u32, rn: u32) {
        let w = 0x4E08_0C00 | ((rn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "dup.2d v{vd}, x{rn}");
    }

    pub fn fadd_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E60_D400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fadd.2d v{vd}, v{vn}, v{vm}");
    }

    pub fn fsub_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4EE0_D400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fsub.2d v{vd}, v{vn}, v{vm}");
    }

    pub fn fmul_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E60_DC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fmul.2d v{vd}, v{vn}, v{vm}");
    }

    pub fn fdiv_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E60_FC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fdiv.2d v{vd}, v{vn}, v{vm}");
    }

    pub fn fminnm_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4EE0_C400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fminnm.2d v{vd}, v{vn}, v{vm}");
    }

    pub fn fmaxnm_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E60_C400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fmaxnm.2d v{vd}, v{vn}, v{vm}");
    }

    pub fn fmla_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E60_CC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "fmla.2d v{vd}, v{vn}, v{vm}");
    }

    pub fn faddp_2d(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E60_D400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "faddp.2d v{vd}, v{vn}, v{vm}");
    }

    /// Bitwise AND across 16 bytes: `and.16b v{vd}, v{vn}, v{vm}`.
    pub fn and_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E20_1C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "and.16b v{vd}, v{vn}, v{vm}");
    }

    /// Bitwise XOR across 16 bytes: `eor.16b v{vd}, v{vn}, v{vm}`.
    pub fn eor_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E20_1C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "eor.16b v{vd}, v{vn}, v{vm}");
    }

    /// Signed `< 0` (MSB test) across 16 bytes: `cmlt.16b v{vd}, v{vn}, #0`.
    pub fn cmlt_16b_zero(&mut self, vd: u32, vn: u32) {
        let w = 0x4E20_A800 | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "cmlt.16b v{vd}, v{vn}, #0");
    }

    /// Reverse bits in 64-bit GPR: `rbit x{rd}, x{rn}`.
    pub fn rbit_64(&mut self, rd: u32, rn: u32) {
        let w = 0xDAC0_0000 | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "rbit x{rd}, x{rn}");
    }

    /// Count leading zeros in 64-bit GPR: `clz x{rd}, x{rn}`.
    pub fn clz_64(&mut self, rd: u32, rn: u32) {
        let w = 0xDAC0_1000 | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "clz x{rd}, x{rn}");
    }

    /// Pairwise add across 16 bytes: `addp.16b v{vd}, v{vn}, v{vm}`.
    pub fn addp_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E20_BC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "addp.16b v{vd}, v{vn}, v{vm}");
    }

    /// 128-bit vector move (`orr v{vd}.16b, v{vn}.16b, v{vn}.16b`).
    pub fn mov_16b(&mut self, vd: u32, vn: u32) {
        if vd == vn {
            return;
        }
        let w = 0x4EA0_1C00 | ((vn & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "mov.16b v{vd}, v{vn}");
    }

    // ---- NEON Codec SIMD (`u8x16` swizzle/ext & `i16x8` `.8h` ops) ----

    /// Single-register byte table lookup: `tbl v{vd}.16b, {v{vn}.16b}, v{vm}.16b`.
    pub fn tbl_16b(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E00_0000 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "tbl.16b v{vd}, {{v{vn}}}, v{vm}");
    }

    /// Extract 16 bytes from `(v{vm} : v{vn})` starting at byte `imm4`: `ext v{vd}.16b, v{vn}.16b, v{vm}.16b, #{imm4}`.
    pub fn ext_16b(&mut self, vd: u32, vn: u32, vm: u32, imm4: u32) {
        debug_assert!(imm4 < 16);
        let w = 0x6E00_0000
            | ((vm & 31) << 16)
            | ((imm4 & 15) << 11)
            | ((vn & 31) << 5)
            | (vd & 31);
        emit_asm!(self, w, "ext.16b v{vd}, v{vn}, v{vm}, #{imm4}");
    }

    /// Duplicate low 16 bits of `w{rn}` across all 8 lanes of `v{vd}.8h`.
    pub fn dup_8h_gpr(&mut self, vd: u32, rn: u32) {
        let w = 0x4E02_0C00 | ((rn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "dup.8h v{vd}, w{rn}");
    }

    pub fn add_8h(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E60_8400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "add.8h v{vd}, v{vn}, v{vm}");
    }

    pub fn sub_8h(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x6E60_8400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "sub.8h v{vd}, v{vn}, v{vm}");
    }

    pub fn mul_8h(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E60_9C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "mul.8h v{vd}, v{vn}, v{vm}");
    }

    /// Signed arithmetic shift right of 8×i16 lanes by immediate `shift` (`1..=16`).
    pub fn sshr_8h_imm(&mut self, vd: u32, vn: u32, shift: u32) {
        debug_assert!((1..=16).contains(&shift));
        let imm7 = 32 - shift;
        let w = 0x4F00_0400 | ((imm7 & 0x7F) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "sshr.8h v{vd}, v{vn}, #{shift}");
    }

    /// Signed shift of 8×i16 lanes by signed shift amount in `v{vm}.8h` (negative = right shift).
    pub fn sshl_8h(&mut self, vd: u32, vn: u32, vm: u32) {
        let w = 0x4E60_4400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "sshl.8h v{vd}, v{vn}, v{vm}");
    }

    /// Signed saturating narrow `i16x8` -> low 8 unsigned bytes (`[0, 255]`): `sqxtun v{vd}.8b, v{vn}.8h`.
    pub fn sqxtun_8b(&mut self, vd: u32, vn: u32) {
        let w = 0x2E21_2800 | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "sqxtun.8b v{vd}, v{vn}");
    }

    /// Signed saturating narrow `i16x8` -> high 8 unsigned bytes (`[0, 255]`): `sqxtun2 v{vd}.16b, v{vn}.8h`.
    pub fn sqxtun2_16b(&mut self, vd: u32, vn: u32) {
        let w = 0x6E21_2800 | ((vn & 31) << 5) | (vd & 31);
        emit_asm!(self, w, "sqxtun2.16b v{vd}, v{vn}");
    }

    // ---- Hardware Atomics (ARMv8.0 LL/SC + Acquire/Release) ----

    pub fn ldar_w(&mut self, rt: u32, rn: u32) {
        let w = 0x88DF_FC00 | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "ldar w{rt}, [x{rn}]");
    }

    pub fn ldar_x(&mut self, rt: u32, rn: u32) {
        let w = 0xC8DF_FC00 | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "ldar x{rt}, [x{rn}]");
    }

    pub fn stlr_w(&mut self, rt: u32, rn: u32) {
        let w = 0x889F_FC00 | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "stlr w{rt}, [x{rn}]");
    }

    pub fn stlr_x(&mut self, rt: u32, rn: u32) {
        let w = 0xC89F_FC00 | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "stlr x{rt}, [x{rn}]");
    }

    pub fn ldaxr_w(&mut self, rt: u32, rn: u32) {
        let w = 0x885F_FC00 | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "ldaxr w{rt}, [x{rn}]");
    }

    pub fn ldaxr_x(&mut self, rt: u32, rn: u32) {
        let w = 0xC85F_FC00 | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "ldaxr x{rt}, [x{rn}]");
    }

    pub fn stlxr_w(&mut self, rs: u32, rt: u32, rn: u32) {
        debug_assert!(rs != rt && rs != rn);
        let w = 0x8800_FC00 | ((rs & 31) << 16) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "stlxr w{rs}, w{rt}, [x{rn}]");
    }

    pub fn stlxr_x(&mut self, rs: u32, rt: u32, rn: u32) {
        debug_assert!(rs != rt && rs != rn);
        let w = 0xC800_FC00 | ((rs & 31) << 16) | ((rn & 31) << 5) | (rt & 31);
        emit_asm!(self, w, "stlxr w{rs}, x{rt}, [x{rn}]");
    }

    pub fn clrex(&mut self) {
        emit_asm!(self, 0xD503_3F5F, "clrex");
    }

    pub fn cmp_reg_w(&mut self, rn: u32, rm: u32) {
        let w = 0x6B00_001F | ((rm & 31) << 16) | ((rn & 31) << 5);
        emit_asm!(self, w, "cmp w{rn}, w{rm}");
    }

    pub fn add_reg_w(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x0B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "add w{rd}, w{rn}, w{rm}");
    }

    pub fn sub_reg_w(&mut self, rd: u32, rn: u32, rm: u32) {
        let w = 0x4B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31);
        emit_asm!(self, w, "sub w{rd}, w{rn}, w{rm}");
    }

    pub fn neg_reg(&mut self, rd: u32, rm: u32) {
        let w = 0xCB00_03E0 | ((rm & 31) << 16) | (rd & 31);
        emit_asm!(self, w, "neg x{rd}, x{rm}");
    }

    // ---- Control Flow & Relocations ----

    pub fn b(&mut self, target: Label) {
        let word_idx = self.code.len();
        self.fixups.push(Fixup { word_idx, kind: FixupKind::B(target) });
        emit_asm!(self, 0x1400_0000, "b {}", self.label_name(target));
    }

    pub fn bl(&mut self, target: Label) {
        let word_idx = self.code.len();
        self.fixups.push(Fixup { word_idx, kind: FixupKind::Bl(target) });
        emit_asm!(self, 0x9400_0000, "bl {}", self.label_name(target));
    }

    pub fn b_cond(&mut self, cond: Cond, target: Label) {
        let word_idx = self.code.len();
        self.fixups.push(Fixup { word_idx, kind: FixupKind::BCond(cond, target) });
        emit_asm!(
            self,
            0x5400_0000 | (cond as u32),
            "b.{} {}",
            cond.name(),
            self.label_name(target)
        );
    }

    pub fn cbz(&mut self, rt: u32, target: Label) {
        let word_idx = self.code.len();
        self.fixups.push(Fixup { word_idx, kind: FixupKind::Cbz(rt, target) });
        emit_asm!(
            self,
            0xB400_0000 | (rt & 31),
            "cbz x{rt}, {}",
            self.label_name(target)
        );
    }

    pub fn cbnz(&mut self, rt: u32, target: Label) {
        let word_idx = self.code.len();
        self.fixups.push(Fixup { word_idx, kind: FixupKind::Cbnz(rt, target) });
        emit_asm!(
            self,
            0xB500_0000 | (rt & 31),
            "cbnz x{rt}, {}",
            self.label_name(target)
        );
    }

    pub fn tbz(&mut self, rt: u32, bit: u32, target: Label) {
        debug_assert!(bit < 64);
        let word_idx = self.code.len();
        self.fixups.push(Fixup { word_idx, kind: FixupKind::Tbz(rt, bit, target) });
        let b5 = (bit >> 5) & 1;
        let b40 = bit & 31;
        emit_asm!(
            self,
            0x3600_0000 | (b5 << 31) | (b40 << 19) | (rt & 31),
            "tbz x{rt}, #{bit}, {}",
            self.label_name(target)
        );
    }

    pub fn tbnz(&mut self, rt: u32, bit: u32, target: Label) {
        debug_assert!(bit < 64);
        let word_idx = self.code.len();
        self.fixups.push(Fixup { word_idx, kind: FixupKind::Tbnz(rt, bit, target) });
        let b5 = (bit >> 5) & 1;
        let b40 = bit & 31;
        emit_asm!(
            self,
            0x3700_0000 | (b5 << 31) | (b40 << 19) | (rt & 31),
            "tbnz x{rt}, #{bit}, {}",
            self.label_name(target)
        );
    }

    pub fn br(&mut self, rn: u32) {
        let w = 0xD61F_0000 | ((rn & 31) << 5);
        emit_asm!(self, w, "br x{rn}");
    }

    pub fn blr(&mut self, rn: u32) {
        let w = 0xD63F_0000 | ((rn & 31) << 5);
        emit_asm!(self, w, "blr x{rn}");
    }

    pub fn ret(&mut self) {
        emit_asm!(self, 0xD65F_03C0, "ret");
    }

    pub fn load_rodata_addr(&mut self, rd: u32, rodata_off: usize) {
        let word_idx = self.code.len();
        self.fixups.push(Fixup {
            word_idx,
            kind: FixupKind::AdrpAddRodata { rd, rodata_off },
        });
        emit_asm!(self, 0x9000_0000 | (rd & 31), "adrp x{rd}, rodata+{rodata_off}@PAGE");
        emit_asm!(self, 0x9100_0000 | ((rd & 31) << 5) | (rd & 31), "add x{rd}, x{rd}, rodata+{rodata_off}@PAGEOFF");
    }

    pub fn load_label_addr(&mut self, rd: u32, label: Label) {
        let word_idx = self.code.len();
        self.fixups.push(Fixup {
            word_idx,
            kind: FixupKind::AdrpAddLabel { rd, label },
        });
        emit_asm!(self, 0x9000_0000 | (rd & 31), "adrp x{rd}, {}@PAGE", self.label_name(label));
        emit_asm!(self, 0x9100_0000 | ((rd & 31) << 5) | (rd & 31), "add x{rd}, x{rd}, {}@PAGEOFF", self.label_name(label));
    }

    pub fn bl_import(&mut self, sym: &str) {
        let slot_idx = self.intern_import(sym);
        let word_idx = self.code.len();
        self.fixups.push(Fixup { word_idx, kind: FixupKind::BlGotThunk { slot_idx } });
        emit_asm!(self, 0x9400_0000, "bl {sym}@PLT");
    }

    /// Load the runtime address of an imported external symbol from the GOT (`adrp` + `ldr`).
    pub fn load_import_addr(&mut self, rd: u32, sym: &str) {
        let slot_idx = self.intern_import(sym);
        let word_idx = self.code.len();
        self.fixups.push(Fixup { word_idx, kind: FixupKind::AdrpLdrGot { rd, slot_idx } });
        emit_asm!(self, 0x9000_0000 | (rd & 31), "adrp x{rd}, {sym}@GOTPAGE");
        emit_asm!(
            self,
            0xF940_0000 | ((rd & 31) << 5) | (rd & 31),
            "ldr x{rd}, [x{rd}, {sym}@GOTPAGEOFF]"
        );
    }

    /// Emit 3-instruction GOT thunks at the end of `__text`, then resolve all fixups
    /// given exact virtual addresses for `__text`, `__const` (rodata), and `__got`.
    pub fn finalize(
        &mut self,
        text_vmaddr: u64,
        rodata_vmaddr: u64,
        got_vmaddr: u64,
    ) -> Result<Vec<u8>, String> {
        // Emit one 3-instruction thunk per import:
        //   adrp x16, got[i]@PAGE
        //   ldr  x16, [x16, got[i]@PAGEOFF]
        //   br   x16
        let mut thunk_word_indices = Vec::with_capacity(self.imports.len());
        for slot_idx in 0..self.imports.len() {
            let word_idx = self.code.len();
            thunk_word_indices.push(word_idx);
            self.fixups.push(Fixup {
                word_idx,
                kind: FixupKind::AdrpLdrGot { rd: 16, slot_idx },
            });
            self.code.push(0x9000_0000 | 16);
            self.code.push(0xF940_0000 | (16 << 5) | 16);
            self.code.push(0xD61F_0000 | (16 << 5));
        }

        let fixups = std::mem::take(&mut self.fixups);
        for f in fixups {
            let pc = text_vmaddr + (f.word_idx as u64) * 4;
            match f.kind {
                FixupKind::B(lbl) => {
                    let target = self.labels[lbl.0].ok_or_else(|| {
                        format!("unbound label `{}`", self.label_name(lbl))
                    })?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] = 0x1400_0000 | ((delta as u32) & 0x03FF_FFFF);
                }
                FixupKind::Bl(lbl) => {
                    let target = self.labels[lbl.0].ok_or_else(|| {
                        format!("unbound label `{}`", self.label_name(lbl))
                    })?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] = 0x9400_0000 | ((delta as u32) & 0x03FF_FFFF);
                }
                FixupKind::BCond(cond, lbl) => {
                    let target = self.labels[lbl.0].ok_or_else(|| {
                        format!("unbound label `{}`", self.label_name(lbl))
                    })?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] =
                        0x5400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (cond as u32);
                }
                FixupKind::Cbz(rt, lbl) => {
                    let target = self.labels[lbl.0].ok_or_else(|| {
                        format!("unbound label `{}`", self.label_name(lbl))
                    })?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] =
                        0xB400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt & 31);
                }
                FixupKind::Cbnz(rt, lbl) => {
                    let target = self.labels[lbl.0].ok_or_else(|| {
                        format!("unbound label `{}`", self.label_name(lbl))
                    })?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] =
                        0xB500_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt & 31);
                }
                FixupKind::Tbz(rt, bit, lbl) => {
                    let target = self.labels[lbl.0].ok_or_else(|| {
                        format!("unbound label `{}`", self.label_name(lbl))
                    })?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    let b5 = (bit >> 5) & 1;
                    let b40 = bit & 31;
                    self.code[f.word_idx] = 0x3600_0000
                        | (b5 << 31)
                        | (b40 << 19)
                        | (((delta as u32) & 0x3FFF) << 5)
                        | (rt & 31);
                }
                FixupKind::Tbnz(rt, bit, lbl) => {
                    let target = self.labels[lbl.0].ok_or_else(|| {
                        format!("unbound label `{}`", self.label_name(lbl))
                    })?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    let b5 = (bit >> 5) & 1;
                    let b40 = bit & 31;
                    self.code[f.word_idx] = 0x3700_0000
                        | (b5 << 31)
                        | (b40 << 19)
                        | (((delta as u32) & 0x3FFF) << 5)
                        | (rt & 31);
                }
                FixupKind::BlGotThunk { slot_idx } => {
                    let target = thunk_word_indices[slot_idx];
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] = 0x9400_0000 | ((delta as u32) & 0x03FF_FFFF);
                }
                FixupKind::AdrpAddRodata { rd, rodata_off } => {
                    let target_va = rodata_vmaddr + rodata_off as u64;
                    patch_adrp_add(&mut self.code, f.word_idx, pc, target_va, rd);
                }
                FixupKind::AdrpAddLabel { rd, label } => {
                    let target = self.labels[label.0].ok_or_else(|| {
                        format!("unbound label `{}`", self.label_name(label))
                    })?;
                    let target_va = text_vmaddr + (target as u64) * 4;
                    patch_adrp_add(&mut self.code, f.word_idx, pc, target_va, rd);
                }
                FixupKind::AdrpLdrGot { rd, slot_idx } => {
                    let target_va = got_vmaddr + (slot_idx as u64) * 8;
                    let pc_page = pc & !0xFFF;
                    let tgt_page = target_va & !0xFFF;
                    let page_delta = ((tgt_page as i64) - (pc_page as i64)) >> 12;
                    self.code[f.word_idx] = encode_adrp(rd, page_delta);
                    let page_off = (target_va & 0xFFF) as u32;
                    debug_assert!(page_off % 8 == 0);
                    let imm12 = page_off / 8;
                    self.code[f.word_idx + 1] =
                        0xF940_0000 | (imm12 << 10) | ((rd & 31) << 5) | (rd & 31);
                }
            }
        }

        let mut bytes = Vec::with_capacity(self.code.len() * 4);
        for w in &self.code {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        Ok(bytes)
    }

    /// Resolve all intra-section branches/calls in place and emit relocations for external
    /// calls and cross-section addresses (`MH_OBJECT` relocatable object output).
    pub fn finalize_object(&mut self) -> Result<(Vec<u8>, Vec<Arm64ObjReloc>), String> {
        let mut relocs = Vec::new();
        let fixups = std::mem::take(&mut self.fixups);
        for f in fixups {
            let byte_off = (f.word_idx * 4) as u32;
            match f.kind {
                FixupKind::B(lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("unbound label `{}`", self.label_name(lbl)))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] = 0x1400_0000 | ((delta as u32) & 0x03FF_FFFF);
                }
                FixupKind::Bl(lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("unbound label `{}`", self.label_name(lbl)))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] = 0x9400_0000 | ((delta as u32) & 0x03FF_FFFF);
                }
                FixupKind::BCond(cond, lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("unbound label `{}`", self.label_name(lbl)))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] =
                        0x5400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (cond as u32);
                }
                FixupKind::Cbz(rt, lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("unbound label `{}`", self.label_name(lbl)))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] =
                        0xB400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt & 31);
                }
                FixupKind::Cbnz(rt, lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("unbound label `{}`", self.label_name(lbl)))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    self.code[f.word_idx] =
                        0xB500_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt & 31);
                }
                FixupKind::Tbz(rt, bit, lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("unbound label `{}`", self.label_name(lbl)))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    let b5 = (bit >> 5) & 1;
                    let b40 = bit & 31;
                    self.code[f.word_idx] = 0x3600_0000
                        | (b5 << 31)
                        | (b40 << 19)
                        | (((delta as u32) & 0x3FFF) << 5)
                        | (rt & 31);
                }
                FixupKind::Tbnz(rt, bit, lbl) => {
                    let target = self.labels[lbl.0]
                        .ok_or_else(|| format!("unbound label `{}`", self.label_name(lbl)))?;
                    let delta = (target as i64) - (f.word_idx as i64);
                    let b5 = (bit >> 5) & 1;
                    let b40 = bit & 31;
                    self.code[f.word_idx] = 0x3700_0000
                        | (b5 << 31)
                        | (b40 << 19)
                        | (((delta as u32) & 0x3FFF) << 5)
                        | (rt & 31);
                }
                FixupKind::BlGotThunk { slot_idx } => {
                    // Direct `bl 0` + ARM64_RELOC_BRANCH26 against external symbol (no thunk needed)
                    self.code[f.word_idx] = 0x9400_0000;
                    relocs.push(Arm64ObjReloc {
                        byte_off,
                        kind: Arm64ObjRelocKind::Branch26 { import_idx: slot_idx },
                    });
                }
                FixupKind::AdrpAddRodata { rd, rodata_off } => {
                    self.code[f.word_idx] = 0x9000_0000 | (rd & 31);
                    self.code[f.word_idx + 1] = 0x9100_0000 | ((rd & 31) << 5) | (rd & 31);
                    relocs.push(Arm64ObjReloc {
                        byte_off,
                        kind: Arm64ObjRelocKind::Page21Rodata { rodata_off },
                    });
                    relocs.push(Arm64ObjReloc {
                        byte_off: byte_off + 4,
                        kind: Arm64ObjRelocKind::PageOff12Rodata { rodata_off },
                    });
                }
                FixupKind::AdrpAddLabel { rd, label } => {
                    let target = self.labels[label.0]
                        .ok_or_else(|| format!("unbound label `{}`", self.label_name(label)))?;
                    let label_byte_off = target * 4;
                    self.code[f.word_idx] = 0x9000_0000 | (rd & 31);
                    self.code[f.word_idx + 1] = 0x9100_0000 | ((rd & 31) << 5) | (rd & 31);
                    relocs.push(Arm64ObjReloc {
                        byte_off,
                        kind: Arm64ObjRelocKind::Page21Label { label_byte_off },
                    });
                    relocs.push(Arm64ObjReloc {
                        byte_off: byte_off + 4,
                        kind: Arm64ObjRelocKind::PageOff12Label { label_byte_off },
                    });
                }
                FixupKind::AdrpLdrGot { rd, slot_idx } => {
                    self.code[f.word_idx] = 0x9000_0000 | (rd & 31);
                    self.code[f.word_idx + 1] = 0xF940_0000 | ((rd & 31) << 5) | (rd & 31);
                    relocs.push(Arm64ObjReloc {
                        byte_off,
                        kind: Arm64ObjRelocKind::GotLoadPage21 { import_idx: slot_idx },
                    });
                    relocs.push(Arm64ObjReloc {
                        byte_off: byte_off + 4,
                        kind: Arm64ObjRelocKind::GotLoadPageOff12 { import_idx: slot_idx },
                    });
                }
            }
        }

        let mut bytes = Vec::with_capacity(self.code.len() * 4);
        for w in &self.code {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        Ok((bytes, relocs))
    }

    /// Number of bytes `__text` will occupy once GOT thunks are appended.
    pub fn predicted_text_size(&self) -> usize {
        (self.code.len() + self.imports.len() * 3) * 4
    }

    pub fn render_asm(&self) -> String {
        self.lines.join("\n")
    }

}

fn encode_adrp(rd: u32, page_delta: i64) -> u32 {
    let imm = (page_delta as u32) & 0x1F_FFFF;
    let immlo = imm & 3;
    let immhi = (imm >> 2) & 0x7_FFFF;
    0x9000_0000 | (immlo << 29) | (immhi << 5) | (rd & 31)
}

fn patch_adrp_add(code: &mut [u32], word_idx: usize, pc: u64, target_va: u64, rd: u32) {
    let pc_page = pc & !0xFFF;
    let tgt_page = target_va & !0xFFF;
    let page_delta = ((tgt_page as i64) - (pc_page as i64)) >> 12;
    code[word_idx] = encode_adrp(rd, page_delta);
    let page_off = (target_va & 0xFFF) as u32;
    code[word_idx + 1] = 0x9100_0000 | (page_off << 10) | ((rd & 31) << 5) | (rd & 31);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::macho::MachOBuilder;
    use std::process::Command;

    #[test]
    fn verify_all_fp_and_neon_encodings_with_otool() {
        let mut a = Asm::new();
        let entry = a.new_label("entry");
        a.bind(entry);

        // Scalar FP <-> GPR bitcasts & FP moves
        a.fmov_s_w(1, 2);
        a.fmov_w_s(3, 4);
        a.fmov_d_x(5, 6);
        a.fmov_x_d(7, 8);
        a.fmov_s(9, 10);
        a.fmov_d(11, 12);

        // Scalar f32 binary ops
        a.fadd_s(1, 2, 3);
        a.fsub_s(4, 5, 6);
        a.fmul_s(7, 8, 9);
        a.fdiv_s(10, 11, 12);
        a.fminnm_s(13, 14, 15);
        a.fmaxnm_s(16, 17, 18);

        // Scalar f64 binary ops
        a.fadd_d(1, 2, 3);
        a.fsub_d(4, 5, 6);
        a.fmul_d(7, 8, 9);
        a.fdiv_d(10, 11, 12);
        a.fminnm_d(13, 14, 15);
        a.fmaxnm_d(16, 17, 18);

        // FMA
        a.fmadd_s(1, 2, 3, 4);
        a.fmadd_d(5, 6, 7, 8);

        // Unary ops
        a.fabs_s(1, 2);
        a.fneg_s(3, 4);
        a.fsqrt_s(5, 6);
        a.fabs_d(7, 8);
        a.fneg_d(9, 10);
        a.fsqrt_d(11, 12);

        // Compare & conditional select
        a.fcmp_s(1, 2);
        a.fcmp_d(3, 4);
        a.fcsel_s(5, 6, 7, Cond::Mi);
        a.fcsel_d(8, 9, 10, Cond::Ls);

        // Conversions
        a.fcvt_d_s(1, 2);
        a.fcvt_s_d(3, 4);
        a.ucvtf_s_x(5, 6);
        a.ucvtf_d_x(7, 8);
        a.scvtf_s_x(9, 10);
        a.scvtf_d_x(11, 12);
        a.fcvtzu_x_s(13, 14);
        a.fcvtzu_x_d(15, 16);
        a.fcvtzs_x_s(17, 18);
        a.fcvtzs_x_d(19, 20);

        // Scalar FP memory ops
        a.ldr_s_imm(1, 31, 16);
        a.str_s_imm(2, 31, 20);
        a.ldr_d_imm(3, 31, 24);
        a.str_d_imm(4, 31, 32);
        a.stp_d_off(8, 9, 31, 48);
        a.ldp_d_off(10, 11, 31, 64);
        a.ldr_s_reg_lsl2(5, 6, 7);
        a.str_s_reg_lsl2(8, 9, 10);
        a.ldr_d_reg_lsl3(11, 12, 13);
        a.str_d_reg_lsl3(14, 15, 16);

        // NEON f32x4 SIMD
        a.dup_4s_lane0(1, 2);
        a.fadd_4s(3, 4, 5);
        a.fsub_4s(6, 7, 8);
        a.fmul_4s(9, 10, 11);
        a.fdiv_4s(12, 13, 14);
        a.fminnm_4s(15, 16, 17);
        a.fmaxnm_4s(18, 19, 20);
        a.fmla_4s(21, 22, 23);
        a.faddp_4s(24, 25, 26);
        a.mov_16b(27, 28);
        a.uhadd_16b(1, 2, 3);
        a.orr_16b(4, 5, 6);
        a.umaxv_16b(7, 8);
        a.umov_b0(9, 7);
        // NEON f64x2 & bitmask helpers
        a.dup_2d_lane0(1, 2);
        a.dup_2d_gpr(3, 4);
        a.fadd_2d(5, 6, 7);
        a.fsub_2d(8, 9, 10);
        a.fmul_2d(11, 12, 13);
        a.fdiv_2d(14, 15, 16);
        a.fminnm_2d(17, 18, 19);
        a.fmaxnm_2d(20, 21, 22);
        a.fmla_2d(23, 24, 25);
        a.faddp_2d(26, 27, 28);
        a.and_16b(1, 2, 3);
        a.addp_16b(4, 5, 6);
        a.ldr_q_imm(29, 31, 80);
        a.str_q_imm(30, 31, 96);
        a.ret();

        let bin = MachOBuilder::build(a, entry, "enc_verify").expect("build mach-o");
        let path = std::env::temp_dir().join("flint_enc_fp_verify");
        std::fs::write(&path, &bin).expect("write binary");

        let out = Command::new("/usr/bin/otool")
            .args(["-tV", path.to_str().unwrap()])
            .output()
            .expect("run otool");
        let _ = std::fs::remove_file(&path);
        assert!(out.status.success(), "otool failed: {}", String::from_utf8_lossy(&out.stderr));

        let dis = String::from_utf8_lossy(&out.stdout);
        // Extract instruction mnemonics + operands (tab-separated after address)
        let insns: Vec<String> = dis
            .lines()
            .filter_map(|line| {
                let (_, rest) = line.split_once('\t')?;
                Some(rest.split_whitespace().collect::<Vec<_>>().join(" "))
            })
            .collect();

        let expected = [
            "fmov s1, w2",
            "fmov w3, s4",
            "fmov d5, x6",
            "fmov x7, d8",
            "fmov s9, s10",
            "fmov d11, d12",
            "fadd s1, s2, s3",
            "fsub s4, s5, s6",
            "fmul s7, s8, s9",
            "fdiv s10, s11, s12",
            "fminnm s13, s14, s15",
            "fmaxnm s16, s17, s18",
            "fadd d1, d2, d3",
            "fsub d4, d5, d6",
            "fmul d7, d8, d9",
            "fdiv d10, d11, d12",
            "fminnm d13, d14, d15",
            "fmaxnm d16, d17, d18",
            "fmadd s1, s2, s3, s4",
            "fmadd d5, d6, d7, d8",
            "fabs s1, s2",
            "fneg s3, s4",
            "fsqrt s5, s6",
            "fabs d7, d8",
            "fneg d9, d10",
            "fsqrt d11, d12",
            "fcmp s1, s2",
            "fcmp d3, d4",
            "fcsel s5, s6, s7, mi",
            "fcsel d8, d9, d10, ls",
            "fcvt d1, s2",
            "fcvt s3, d4",
            "ucvtf s5, x6",
            "ucvtf d7, x8",
            "scvtf s9, x10",
            "scvtf d11, x12",
            "fcvtzu x13, s14",
            "fcvtzu x15, d16",
            "fcvtzs x17, s18",
            "fcvtzs x19, d20",
            "ldr s1, [sp, #0x10]",
            "str s2, [sp, #0x14]",
            "ldr d3, [sp, #0x18]",
            "str d4, [sp, #0x20]",
            "stp d8, d9, [sp, #0x30]",
            "ldp d10, d11, [sp, #0x40]",
            "ldr s5, [x6, x7, lsl #2]",
            "str s8, [x9, x10, lsl #2]",
            "ldr d11, [x12, x13, lsl #3]",
            "str d14, [x15, x16, lsl #3]",
            "dup.4s v1, v2[0]",
            "fadd.4s v3, v4, v5",
            "fsub.4s v6, v7, v8",
            "fmul.4s v9, v10, v11",
            "fdiv.4s v12, v13, v14",
            "fminnm.4s v15, v16, v17",
            "fmaxnm.4s v18, v19, v20",
            "fmla.4s v21, v22, v23",
            "faddp.4s v24, v25, v26",
            "mov.16b v27, v28",
            "uhadd.16b v1, v2, v3",
            "orr.16b v4, v5, v6",
            "umaxv.16b b7, v8",
            "umov.b w9, v7[0]",
            "dup.2d v1, v2[0]",
            "dup.2d v3, x4",
            "fadd.2d v5, v6, v7",
            "fsub.2d v8, v9, v10",
            "fmul.2d v11, v12, v13",
            "fdiv.2d v14, v15, v16",
            "fminnm.2d v17, v18, v19",
            "fmaxnm.2d v20, v21, v22",
            "fmla.2d v23, v24, v25",
            "faddp.2d v26, v27, v28",
            "and.16b v1, v2, v3",
            "addp.16b v4, v5, v6",
            "ldr q29, [sp, #0x50]",
            "str q30, [sp, #0x60]",
            "ret",
        ];

        assert_eq!(
            insns.len(),
            expected.len(),
            "instruction count mismatch:\nactual:\n{}\n",
            insns.join("\n")
        );
        for (i, (act, exp)) in insns.iter().zip(expected.iter()).enumerate() {
            assert_eq!(act, exp, "instruction #{i} mismatch!\nfull disasm:\n{dis}");
        }
    }
}
