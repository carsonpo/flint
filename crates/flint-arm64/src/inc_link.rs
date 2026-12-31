//! Relocatable per-function ARM64 machine-code units, compact binary cache codec,
//! and fast in-process Mach-O relinker for sub-50ms warm incremental builds.

use crate::enc::{Asm, Label};
use crate::macho::MachOBuilder;
use std::collections::{HashMap, HashSet};

const INC_MAGIC: &[u8; 8] = b"FLINC01\0";

#[derive(Debug, Clone)]
pub enum RelocExtFixup {
    BlSym { word_idx: u32, sym: String },
    BSym { word_idx: u32, sym: String },
    AdrpAddSym { word_idx: u32, rd: u8, sym: String },
    AdrpAddRodata { word_idx: u32, rd: u8, rodata_idx: u32 },
    AdrpLdrGot { word_idx: u32, rd: u8, import_sym: String },
    BlGotThunk { word_idx: u32, import_sym: String },
}

#[derive(Debug, Clone)]
pub struct RelocArm64Fn {
    pub name: String,
    /// Additional global labels bound inside `code` (e.g. trampoline inside `run_slice_jobs`).
    pub extra_syms: Vec<(String, u32)>,
    pub code: Vec<u32>,
    pub fixups: Vec<RelocExtFixup>,
}

#[derive(Debug, Clone)]
pub struct RelocArm64Image {
    pub entry_sym: String,
    pub extra_dylibs: Vec<String>,
    /// Null-terminated rodata blobs added in exact order via `Asm::add_rodata`.
    pub rodata_items: Vec<Vec<u8>>,
    pub funcs: Vec<RelocArm64Fn>,
}

impl RelocArm64Image {
    /// Replace all functions starting with `prefix` (`"__m50__"`) with `new_funcs`,
    /// deduplicating/appending `new_rodata` and verifying every referenced symbol exists.
    /// Returns `Ok(())` on success, or `Err(reason)` when a full rebuild is required
    /// (e.g. a brand-new external symbol or dylib dependency was introduced).
    pub fn patch_module_prefix(
        &mut self,
        prefix: &str,
        new_rodata: &[Vec<u8>],
        mut new_funcs: Vec<RelocArm64Fn>,
        new_extra_dylibs: &[String],
    ) -> Result<(), String> {
        // 1. Any new dylib/framework link requires a full rebuild.
        for d in new_extra_dylibs {
            if !self.extra_dylibs.iter().any(|existing| existing == d) {
                return Err(format!("new dylib dependency `{d}`"));
            }
        }

        // 2. Deduplicate/append new rodata items and remap `AdrpAddRodata` indices in `new_funcs`.
        let mut rodata_remap: Vec<u32> = Vec::with_capacity(new_rodata.len());
        {
            let mut rodata_map: HashMap<&[u8], u32> =
                HashMap::with_capacity(self.rodata_items.len());
            for (i, item) in self.rodata_items.iter().enumerate() {
                rodata_map.entry(item.as_slice()).or_insert(i as u32);
            }
            let mut to_append: Vec<Vec<u8>> = Vec::new();
            let mut appended_map: HashMap<&[u8], u32> = HashMap::new();
            let base_len = self.rodata_items.len() as u32;
            for item in new_rodata {
                if let Some(&idx) = rodata_map.get(item.as_slice()) {
                    rodata_remap.push(idx);
                } else if let Some(&idx) = appended_map.get(item.as_slice()) {
                    rodata_remap.push(idx);
                } else {
                    let idx = base_len + to_append.len() as u32;
                    appended_map.insert(item.as_slice(), idx);
                    to_append.push(item.clone());
                    rodata_remap.push(idx);
                }
            }
            self.rodata_items.extend(to_append);
        }
        for f in &mut new_funcs {
            for fx in &mut f.fixups {
                if let RelocExtFixup::AdrpAddRodata { rodata_idx, .. } = fx {
                    let old = *rodata_idx as usize;
                    let Some(&mapped) = rodata_remap.get(old) else {
                        return Err(format!("invalid rodata index {old}"));
                    };
                    *rodata_idx = mapped;
                }
            }
        }

        // 3. Collect all defined symbols outside `prefix` + newly defined symbols inside `prefix`.
        {
            let mut defined: HashSet<&str> =
                HashSet::with_capacity(self.funcs.len() + new_funcs.len());
            for f in &self.funcs {
                if !f.name.starts_with(prefix) {
                    defined.insert(f.name.as_str());
                    for (es, _) in &f.extra_syms {
                        defined.insert(es.as_str());
                    }
                }
            }
            for f in &new_funcs {
                defined.insert(f.name.as_str());
                for (es, _) in &f.extra_syms {
                    defined.insert(es.as_str());
                }
            }

            // Verify all external symbol calls in `new_funcs` exist (catches brand-new stdlib generics).
            for f in &new_funcs {
                for fx in &f.fixups {
                    match fx {
                        RelocExtFixup::BlSym { sym, .. }
                        | RelocExtFixup::BSym { sym, .. }
                        | RelocExtFixup::AdrpAddSym { sym, .. } => {
                            if !defined.contains(sym.as_str()) {
                                return Err(format!("missing external symbol `{sym}`"));
                            }
                        }
                        _ => {}
                    }
                }
            }

            // Also verify no surviving function outside `prefix` references a deleted `prefix` symbol.
            for f in &self.funcs {
                if f.name.starts_with(prefix) {
                    continue;
                }
                for fx in &f.fixups {
                    match fx {
                        RelocExtFixup::BlSym { sym, .. }
                        | RelocExtFixup::BSym { sym, .. }
                        | RelocExtFixup::AdrpAddSym { sym, .. } => {
                            if sym.starts_with(prefix) && !defined.contains(sym.as_str()) {
                                return Err(format!("removed referenced symbol `{sym}`"));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // 4. Splice `new_funcs` in place of old `prefix` functions.
        let insert_pos = self
            .funcs
            .iter()
            .position(|f| f.name.starts_with(prefix))
            .unwrap_or(self.funcs.len());
        self.funcs.retain(|f| !f.name.starts_with(prefix));
        let pos = insert_pos.min(self.funcs.len());
        self.funcs.splice(pos..pos, new_funcs);
        Ok(())
    }

    /// Link all relocatable ARM64 function units into a self-signed macOS ARM64 Mach-O binary.
    /// Returns `(binary_bytes, code_bytes)`.
    pub fn link_macho(&self, ident: &str) -> Result<(Vec<u8>, usize), String> {
        let mut a = Asm::new_fast();
        let mut rodata_offs: Vec<usize> = Vec::with_capacity(self.rodata_items.len());
        for blob in &self.rodata_items {
            rodata_offs.push(a.add_rodata(blob));
        }

        let mut sym_to_lbl: HashMap<&str, Label> = HashMap::with_capacity(self.funcs.len() + 8);
        let mut fn_lbls: Vec<Label> = Vec::with_capacity(self.funcs.len());
        let mut extra_lbls: Vec<Vec<(Label, u32)>> = Vec::with_capacity(self.funcs.len());

        for f in &self.funcs {
            let lbl = a.new_label(&f.name);
            a.add_symbol(&f.name, lbl);
            sym_to_lbl.insert(f.name.as_str(), lbl);
            fn_lbls.push(lbl);
            let mut el = Vec::with_capacity(f.extra_syms.len());
            for (ename, woff) in &f.extra_syms {
                let l = a.new_label(ename);
                a.add_symbol(ename, l);
                sym_to_lbl.insert(ename.as_str(), l);
                el.push((l, *woff));
            }
            extra_lbls.push(el);
        }

        let total_words: usize = self.funcs.iter().map(|f| f.code.len()).sum();
        a.code.reserve(total_words);

        for (i, f) in self.funcs.iter().enumerate() {
            let word_base = a.code.len();
            a.bind(fn_lbls[i]);
            a.code.extend_from_slice(&f.code);
            for &(elbl, woff) in &extra_lbls[i] {
                a.bind_at(elbl, word_base + woff as usize);
            }
            for fx in &f.fixups {
                match fx {
                    RelocExtFixup::BlSym { word_idx, sym } => {
                        let &lbl = sym_to_lbl
                            .get(sym.as_str())
                            .ok_or_else(|| format!("unresolved BL symbol `{sym}`"))?;
                        a.push_bl_fixup(word_base + *word_idx as usize, lbl);
                    }
                    RelocExtFixup::BSym { word_idx, sym } => {
                        let &lbl = sym_to_lbl
                            .get(sym.as_str())
                            .ok_or_else(|| format!("unresolved B symbol `{sym}`"))?;
                        a.push_b_fixup(word_base + *word_idx as usize, lbl);
                    }
                    RelocExtFixup::AdrpAddSym { word_idx, rd, sym } => {
                        let &lbl = sym_to_lbl
                            .get(sym.as_str())
                            .ok_or_else(|| format!("unresolved ADRP symbol `{sym}`"))?;
                        a.push_adrp_add_label_fixup(
                            word_base + *word_idx as usize,
                            *rd as u32,
                            lbl,
                        );
                    }
                    RelocExtFixup::AdrpAddRodata { word_idx, rd, rodata_idx } => {
                        let &roff = rodata_offs
                            .get(*rodata_idx as usize)
                            .ok_or_else(|| format!("invalid rodata index {rodata_idx}"))?;
                        a.push_adrp_add_rodata_fixup(
                            word_base + *word_idx as usize,
                            *rd as u32,
                            roff,
                        );
                    }
                    RelocExtFixup::AdrpLdrGot { word_idx, rd, import_sym } => {
                        let slot = a.intern_import(import_sym);
                        a.push_adrp_ldr_got_fixup(
                            word_base + *word_idx as usize,
                            *rd as u32,
                            slot,
                        );
                    }
                    RelocExtFixup::BlGotThunk { word_idx, import_sym } => {
                        let slot = a.intern_import(import_sym);
                        a.push_bl_got_thunk_fixup(word_base + *word_idx as usize, slot);
                    }
                }
            }
        }

        let &entry_lbl = sym_to_lbl
            .get(self.entry_sym.as_str())
            .ok_or_else(|| format!("missing entry symbol `{}`", self.entry_sym))?;
        let code_bytes = a.predicted_text_size();
        let binary = MachOBuilder::build_with_links(a, entry_lbl, ident, &self.extra_dylibs)
            .map_err(|e| e.0)?;
        Ok((binary, code_bytes))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let est_words: usize = self.funcs.iter().map(|f| f.code.len()).sum();
        let mut out = Vec::with_capacity(est_words * 4 + self.funcs.len() * 64 + 4096);
        out.extend_from_slice(INC_MAGIC);
        put_str(&mut out, &self.entry_sym);
        put_u32(&mut out, self.extra_dylibs.len() as u32);
        for d in &self.extra_dylibs {
            put_str(&mut out, d);
        }
        put_u32(&mut out, self.rodata_items.len() as u32);
        for r in &self.rodata_items {
            put_bytes(&mut out, r);
        }
        put_u32(&mut out, self.funcs.len() as u32);
        for f in &self.funcs {
            put_str(&mut out, &f.name);
            put_u32(&mut out, f.extra_syms.len() as u32);
            for (es, woff) in &f.extra_syms {
                put_str(&mut out, es);
                put_u32(&mut out, *woff);
            }
            put_u32(&mut out, f.code.len() as u32);
            for &w in &f.code {
                out.extend_from_slice(&w.to_le_bytes());
            }
            put_u32(&mut out, f.fixups.len() as u32);
            for fx in &f.fixups {
                match fx {
                    RelocExtFixup::BlSym { word_idx, sym } => {
                        out.push(1);
                        put_u32(&mut out, *word_idx);
                        put_str(&mut out, sym);
                    }
                    RelocExtFixup::BSym { word_idx, sym } => {
                        out.push(2);
                        put_u32(&mut out, *word_idx);
                        put_str(&mut out, sym);
                    }
                    RelocExtFixup::AdrpAddSym { word_idx, rd, sym } => {
                        out.push(3);
                        put_u32(&mut out, *word_idx);
                        out.push(*rd);
                        put_str(&mut out, sym);
                    }
                    RelocExtFixup::AdrpAddRodata { word_idx, rd, rodata_idx } => {
                        out.push(4);
                        put_u32(&mut out, *word_idx);
                        out.push(*rd);
                        put_u32(&mut out, *rodata_idx);
                    }
                    RelocExtFixup::AdrpLdrGot { word_idx, rd, import_sym } => {
                        out.push(5);
                        put_u32(&mut out, *word_idx);
                        out.push(*rd);
                        put_str(&mut out, import_sym);
                    }
                    RelocExtFixup::BlGotThunk { word_idx, import_sym } => {
                        out.push(6);
                        put_u32(&mut out, *word_idx);
                        put_str(&mut out, import_sym);
                    }
                }
            }
        }
        out
    }

    pub fn from_bytes(data: &[u8]) -> Option<Self> {
        if data.len() < 8 || &data[0..8] != INC_MAGIC {
            return None;
        }
        let mut cur = 8usize;
        let entry_sym = get_str(data, &mut cur)?;
        let n_dylibs = get_u32(data, &mut cur)? as usize;
        let mut extra_dylibs = Vec::with_capacity(n_dylibs);
        for _ in 0..n_dylibs {
            extra_dylibs.push(get_str(data, &mut cur)?);
        }
        let n_rodata = get_u32(data, &mut cur)? as usize;
        let mut rodata_items = Vec::with_capacity(n_rodata);
        for _ in 0..n_rodata {
            rodata_items.push(get_bytes(data, &mut cur)?);
        }
        let n_funcs = get_u32(data, &mut cur)? as usize;
        let mut funcs = Vec::with_capacity(n_funcs);
        for _ in 0..n_funcs {
            let name = get_str(data, &mut cur)?;
            let n_extra = get_u32(data, &mut cur)? as usize;
            let mut extra_syms = Vec::with_capacity(n_extra);
            for _ in 0..n_extra {
                let es = get_str(data, &mut cur)?;
                let woff = get_u32(data, &mut cur)?;
                extra_syms.push((es, woff));
            }
            let n_words = get_u32(data, &mut cur)? as usize;
            let byte_len = n_words.checked_mul(4)?;
            if cur.checked_add(byte_len)? > data.len() {
                return None;
            }
            let mut code = Vec::with_capacity(n_words);
            for chunk in data[cur..cur + byte_len].chunks_exact(4) {
                code.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            cur += byte_len;
            let n_fixups = get_u32(data, &mut cur)? as usize;
            let mut fixups = Vec::with_capacity(n_fixups);
            for _ in 0..n_fixups {
                let tag = *data.get(cur)?;
                cur += 1;
                match tag {
                    1 => {
                        let word_idx = get_u32(data, &mut cur)?;
                        let sym = get_str(data, &mut cur)?;
                        fixups.push(RelocExtFixup::BlSym { word_idx, sym });
                    }
                    2 => {
                        let word_idx = get_u32(data, &mut cur)?;
                        let sym = get_str(data, &mut cur)?;
                        fixups.push(RelocExtFixup::BSym { word_idx, sym });
                    }
                    3 => {
                        let word_idx = get_u32(data, &mut cur)?;
                        let rd = *data.get(cur)?;
                        cur += 1;
                        let sym = get_str(data, &mut cur)?;
                        fixups.push(RelocExtFixup::AdrpAddSym { word_idx, rd, sym });
                    }
                    4 => {
                        let word_idx = get_u32(data, &mut cur)?;
                        let rd = *data.get(cur)?;
                        cur += 1;
                        let rodata_idx = get_u32(data, &mut cur)?;
                        fixups.push(RelocExtFixup::AdrpAddRodata {
                            word_idx,
                            rd,
                            rodata_idx,
                        });
                    }
                    5 => {
                        let word_idx = get_u32(data, &mut cur)?;
                        let rd = *data.get(cur)?;
                        cur += 1;
                        let import_sym = get_str(data, &mut cur)?;
                        fixups.push(RelocExtFixup::AdrpLdrGot {
                            word_idx,
                            rd,
                            import_sym,
                        });
                    }
                    6 => {
                        let word_idx = get_u32(data, &mut cur)?;
                        let import_sym = get_str(data, &mut cur)?;
                        fixups.push(RelocExtFixup::BlGotThunk {
                            word_idx,
                            import_sym,
                        });
                    }
                    _ => return None,
                }
            }
            funcs.push(RelocArm64Fn {
                name,
                extra_syms,
                code,
                fixups,
            });
        }
        Some(Self {
            entry_sym,
            extra_dylibs,
            rodata_items,
            funcs,
        })
    }
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    put_u32(out, b.len() as u32);
    out.extend_from_slice(b);
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_bytes(out, s.as_bytes());
}

fn get_u32(data: &[u8], cur: &mut usize) -> Option<u32> {
    if *cur + 4 > data.len() {
        return None;
    }
    let v = u32::from_le_bytes([data[*cur], data[*cur + 1], data[*cur + 2], data[*cur + 3]]);
    *cur += 4;
    Some(v)
}

fn get_bytes(data: &[u8], cur: &mut usize) -> Option<Vec<u8>> {
    let len = get_u32(data, cur)? as usize;
    if cur.checked_add(len)? > data.len() {
        return None;
    }
    let out = data[*cur..*cur + len].to_vec();
    *cur += len;
    Some(out)
}

fn get_str(data: &[u8], cur: &mut usize) -> Option<String> {
    let b = get_bytes(data, cur)?;
    String::from_utf8(b).ok()
}
