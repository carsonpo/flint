//! Self-contained Linux x86-64 ELF64 dynamic executable emitter.
//! Links `libc.so.6` and `libdl.so.2` via `.dynamic` + `.rela.dyn` (`R_X86_64_GLOB_DAT`),
//! with zero `gcc`, zero `as`, zero `ld`, and zero `crt1.o`.

use crate::enc::{import_st_info, Label, X64Asm, X64ObjRelocKind};
use std::collections::BTreeSet;

const BASE_VA: u64 = 0x0040_0000;
const PAGE_SIZE: u64 = 0x1000;

const ET_REL: u16 = 1;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const R_X86_64_PC32: u64 = 2;
const R_X86_64_GOTPCREL: u64 = 9;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const PT_PHDR: u32 = 6;
const PT_GNU_STACK: u32 = 0x6474_E551;

const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const DT_NULL: u64 = 0;
const DT_NEEDED: u64 = 1;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELAENT: u64 = 9;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_SONAME: u64 = 14;
const DT_FLAGS: u64 = 30;
const DF_BIND_NOW: u64 = 0x8;

const R_X86_64_GLOB_DAT: u64 = 6;

#[derive(Debug)]
pub struct ElfError(pub String);

impl std::fmt::Display for ElfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ElfError: {}", self.0)
    }
}

impl std::error::Error for ElfError {}

pub struct Elf64Builder;

impl Elf64Builder {
    pub fn build(asm: X64Asm, entry_label: Label) -> Result<Vec<u8>, ElfError> {
        Self::build_with_links(asm, entry_label, &[])
    }

    pub fn build_with_links(
        asm: X64Asm,
        entry_label: Label,
        extra_libs: &[String],
    ) -> Result<Vec<u8>, ElfError> {
        let entry_rel = asm
            .label_offset(entry_label)
            .ok_or_else(|| ElfError("entry label not bound".to_string()))?;

        let interp = b"/lib64/ld-linux-x86-64.so.2\0";
        let imports = asm.imports.clone();

        // Build `.dynstr`: "\0libc.so.6\0libdl.so.2\0<extra_libs...><imports...>"
        let mut dynstr = vec![0u8];
        let libc_str_off = dynstr.len() as u64;
        dynstr.extend_from_slice(b"libc.so.6\0");
        let libdl_str_off = dynstr.len() as u64;
        dynstr.extend_from_slice(b"libdl.so.2\0");

        let mut seen_libs: BTreeSet<String> = BTreeSet::new();
        seen_libs.insert("libc.so.6".to_string());
        seen_libs.insert("libdl.so.2".to_string());
        let mut extra_lib_offs: Vec<u64> = Vec::new();
        for lib in extra_libs {
            if !lib.is_empty() && seen_libs.insert(lib.clone()) {
                extra_lib_offs.push(dynstr.len() as u64);
                dynstr.extend_from_slice(lib.as_bytes());
                dynstr.push(0);
            }
        }

        let mut sym_name_offs = Vec::with_capacity(imports.len());
        for s in &imports {
            sym_name_offs.push(dynstr.len() as u32);
            dynstr.extend_from_slice(s.as_bytes());
            dynstr.push(0);
        }

        // `.dynsym`: index 0 is STN_UNDEF (24 zero bytes), then 1 entry per import (STB_GLOBAL|STT_FUNC = 0x12)
        let nsyms = 1 + imports.len();
        let mut dynsym = Vec::with_capacity(nsyms * 24);
        dynsym.extend_from_slice(&[0u8; 24]);
        for (name_off, sym) in sym_name_offs.into_iter().zip(&imports) {
            put_u32(&mut dynsym, name_off);
            dynsym.push(import_st_info(sym));
            dynsym.push(0);    // STV_DEFAULT
            put_u16(&mut dynsym, 0); // SHN_UNDEF
            put_u64(&mut dynsym, 0); // st_value
            put_u64(&mut dynsym, 0); // st_size
        }

        // Minimal SysV `.hash` table (nbucket=1, nchain=nsyms, all zeros — no exported syms)
        let mut hash_tbl = Vec::with_capacity((2 + 1 + nsyms) * 4);
        put_u32(&mut hash_tbl, 1);
        put_u32(&mut hash_tbl, nsyms as u32);
        put_u32(&mut hash_tbl, 0);
        for _ in 0..nsyms {
            put_u32(&mut hash_tbl, 0);
        }

        // Layout inside RX PT_LOAD (fileoff 0, VA = BASE_VA):
        //   0x000: Elf64_Ehdr (64)
        //   0x040: 5 * Elf64_Phdr (5 * 56 = 280)
        //   .interp
        //   .hash (4-aligned)
        //   .dynsym (8-aligned)
        //   .dynstr
        //   .rela.dyn (8-aligned, 24 bytes per import)
        //   .text (16-aligned)
        //   .rodata (16-aligned)
        let phdr_off = 64u64;
        let num_phdrs = 5u16;
        let phdr_size = (num_phdrs as u64) * 56;

        let interp_off = phdr_off + phdr_size;
        let hash_off = align_up(interp_off + interp.len() as u64, 4);
        let dynsym_off = align_up(hash_off + hash_tbl.len() as u64, 8);
        let dynstr_off = dynsym_off + dynsym.len() as u64;
        let rela_off = align_up(dynstr_off + dynstr.len() as u64, 8);
        let rela_size = (imports.len() as u64) * 24;
        let text_off = align_up(rela_off + rela_size, 16);
        let text_len = asm.code.len() as u64;
        let rodata_off = align_up(text_off + text_len, 16);
        let rodata_len = asm.rodata.len() as u64;

        let rx_file_end = rodata_off + rodata_len;
        let rw_file_off = align_up(rx_file_end, PAGE_SIZE);
        let rw_va = BASE_VA + rw_file_off;

        // Layout inside RW PT_LOAD:
        //   .dynamic ((12 + extra_lib_offs.len()) * 16 bytes)
        //   .got (imports.len() * 8 bytes)
        let dynamic_va = rw_va;
        let dynamic_entries = 12u64 + (extra_lib_offs.len() as u64);
        let dynamic_size = dynamic_entries * 16;
        let got_va = align_up(dynamic_va + dynamic_size, 8);
        let got_size = (imports.len() as u64) * 8;
        let rw_size = (got_va - rw_va) + got_size.max(8);

        // Finalize x86-64 machine code with exact virtual addresses!
        let text_va = BASE_VA + text_off;
        let rodata_va = BASE_VA + rodata_off;
        let entry_va = text_va + entry_rel as u64;

        // Resolve ELF64 `.symtab`/`.strtab` function symbols before `finalize` consumes `asm`.
        let mut raw_syms: Vec<(String, u64)> = Vec::with_capacity(asm.symbols.len());
        for (name, lbl) in &asm.symbols {
            if let Some(rel) = asm.label_offset(*lbl) {
                raw_syms.push((name.clone(), rel as u64));
            }
        }
        raw_syms.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let (code_bytes, rodata_bytes, _) = asm
            .finalize(text_va, rodata_va, got_va)
            .map_err(ElfError)?;

        // Compute each function's byte size (`next_different_offset - off`) so `perf`, `gdb`,
        // `objdump -d`, and `readelf -s` resolve exact symbol boundaries.
        let mut local_syms: Vec<(String, u64, u64)> = Vec::new();
        let mut global_syms: Vec<(String, u64, u64)> = Vec::new();
        for (i, (name, rel)) in raw_syms.iter().enumerate() {
            let next_off = raw_syms[i + 1..]
                .iter()
                .find(|(_, r2)| *r2 > *rel)
                .map(|(_, r2)| *r2)
                .unwrap_or(code_bytes.len() as u64);
            let sz = next_off.saturating_sub(*rel);
            let va = text_va + *rel;
            if name == "_start" || name == "main" {
                global_syms.push((name.clone(), va, sz));
            } else {
                local_syms.push((name.clone(), va, sz));
            }
        }

        let mut strtab = vec![0u8];
        let mut symtab = Vec::with_capacity((1 + local_syms.len() + global_syms.len()) * 24);
        symtab.extend_from_slice(&[0u8; 24]); // [0] STN_UNDEF
        for (name, va, sz) in &local_syms {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            put_elf_sym(&mut symtab, strx, 0x02, 0, 1, *va, *sz); // STB_LOCAL | STT_FUNC
        }
        let first_global_sym = (1 + local_syms.len()) as u32;
        for (name, va, sz) in &global_syms {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            put_elf_sym(&mut symtab, strx, 0x12, 0, 1, *va, *sz); // STB_GLOBAL | STT_FUNC
        }

        // Build `.rela.dyn`: one `R_X86_64_GLOB_DAT` per GOT slot
        let mut rela = Vec::with_capacity(rela_size as usize);
        for i in 0..imports.len() {
            let slot_va = got_va + (i as u64) * 8;
            let sym_idx = (i + 1) as u64; // 0 is STN_UNDEF
            put_u64(&mut rela, slot_va);
            put_u64(&mut rela, (sym_idx << 32) | R_X86_64_GLOB_DAT);
            put_u64(&mut rela, 0); // addend
        }

        // Build `.dynamic`
        let mut dynamic = Vec::with_capacity(dynamic_size as usize);
        let mut dyn_pairs: Vec<(u64, u64)> = Vec::with_capacity(dynamic_entries as usize);
        dyn_pairs.push((DT_NEEDED, libc_str_off));
        dyn_pairs.push((DT_NEEDED, libdl_str_off));
        for &off in &extra_lib_offs {
            dyn_pairs.push((DT_NEEDED, off));
        }
        dyn_pairs.extend_from_slice(&[
            (DT_HASH, BASE_VA + hash_off),
            (DT_STRTAB, BASE_VA + dynstr_off),
            (DT_SYMTAB, BASE_VA + dynsym_off),
            (DT_STRSZ, dynstr.len() as u64),
            (DT_SYMENT, 24),
            (DT_RELA, BASE_VA + rela_off),
            (DT_RELASZ, rela_size),
            (DT_RELAENT, 24),
            (DT_FLAGS, DF_BIND_NOW),
            (DT_NULL, 0),
        ]);
        for (tag, val) in dyn_pairs {
            put_u64(&mut dynamic, tag);
            put_u64(&mut dynamic, val);
        }

        // Build non-alloc section headers (`.text`, `.rodata`, `.symtab`, `.strtab`, `.shstrtab`)
        // appended after the RW PT_LOAD segment so `perf`, `objdump -d`, `readelf -s`, `nm`, and
        // `gdb` see every function symbol while Linux `PT_LOAD` execution remains untouched.
        let mut shstrtab = vec![0u8];
        let mut add_sh = |s: &str| -> u32 {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(s.as_bytes());
            shstrtab.push(0);
            off
        };
        let sh_text = add_sh(".text");
        let sh_rodata = add_sh(".rodata");
        let sh_symtab = add_sh(".symtab");
        let sh_strtab = add_sh(".strtab");
        let sh_shstrtab = add_sh(".shstrtab");

        let symtab_off = align_up(rw_file_off + rw_size, 8);
        let strtab_off = symtab_off + symtab.len() as u64;
        let shstrtab_off = strtab_off + strtab.len() as u64;
        let shdr_off = align_up(shstrtab_off + shstrtab.len() as u64, 8);
        let num_shdrs = 6u16;
        let shdr_total_size = (num_shdrs as u64) * 64;

        // Assemble full ELF64 binary
        let total_size = (shdr_off + shdr_total_size) as usize;
        let mut img = Vec::with_capacity(total_size);

        // 1. Elf64_Ehdr (64 bytes)
        img.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0]); // 64-bit LE, SysV
        img.extend_from_slice(&[0u8; 8]);
        put_u16(&mut img, ET_EXEC);
        put_u16(&mut img, EM_X86_64);
        put_u32(&mut img, 1); // EV_CURRENT
        put_u64(&mut img, entry_va);
        put_u64(&mut img, phdr_off);
        put_u64(&mut img, shdr_off); // e_shoff
        put_u32(&mut img, 0); // e_flags
        put_u16(&mut img, 64); // e_ehsize
        put_u16(&mut img, 56); // e_phentsize
        put_u16(&mut img, num_phdrs);
        put_u16(&mut img, 64); // e_shentsize
        put_u16(&mut img, num_shdrs); // e_shnum
        put_u16(&mut img, 5); // e_shstrndx (.shstrtab)

        // 2. Program headers (5 * 56 bytes)
        put_phdr(&mut img, PT_PHDR, PF_R, phdr_off, BASE_VA + phdr_off, phdr_size, phdr_size, 8);
        put_phdr(
            &mut img,
            PT_INTERP,
            PF_R,
            interp_off,
            BASE_VA + interp_off,
            interp.len() as u64,
            interp.len() as u64,
            1,
        );
        put_phdr(
            &mut img,
            PT_LOAD,
            PF_R | PF_X,
            0,
            BASE_VA,
            rx_file_end,
            rx_file_end,
            PAGE_SIZE,
        );
        put_phdr(
            &mut img,
            PT_LOAD,
            PF_R | PF_W,
            rw_file_off,
            rw_va,
            rw_size,
            rw_size,
            PAGE_SIZE,
        );
        put_phdr(
            &mut img,
            PT_DYNAMIC,
            PF_R | PF_W,
            rw_file_off,
            dynamic_va,
            dynamic_size,
            dynamic_size,
            8,
        );

        // 3. RX segment contents
        pad_abs(&mut img, interp_off as usize);
        img.extend_from_slice(interp);
        pad_abs(&mut img, hash_off as usize);
        img.extend_from_slice(&hash_tbl);
        pad_abs(&mut img, dynsym_off as usize);
        img.extend_from_slice(&dynsym);
        pad_abs(&mut img, dynstr_off as usize);
        img.extend_from_slice(&dynstr);
        pad_abs(&mut img, rela_off as usize);
        img.extend_from_slice(&rela);
        pad_abs(&mut img, text_off as usize);
        img.extend_from_slice(&code_bytes);
        pad_abs(&mut img, rodata_off as usize);
        img.extend_from_slice(&rodata_bytes);

        // 4. RW segment contents (.dynamic + zeroed .got)
        pad_abs(&mut img, rw_file_off as usize);
        img.extend_from_slice(&dynamic);

        // 5. `.symtab`, `.strtab`, `.shstrtab`, and section headers
        pad_abs(&mut img, symtab_off as usize);
        img.extend_from_slice(&symtab);
        debug_assert_eq!(img.len(), strtab_off as usize);
        img.extend_from_slice(&strtab);
        debug_assert_eq!(img.len(), shstrtab_off as usize);
        img.extend_from_slice(&shstrtab);
        pad_abs(&mut img, shdr_off as usize);
        // [0] SHT_NULL
        put_shdr(&mut img, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        // [1] .text (SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=0x6)
        put_shdr(&mut img, sh_text, 1, 0x6, text_va, text_off, text_len, 0, 0, 16, 0);
        // [2] .rodata (SHT_PROGBITS=1, SHF_ALLOC=0x2)
        put_shdr(&mut img, sh_rodata, 1, 0x2, rodata_va, rodata_off, rodata_len, 0, 0, 16, 0);
        // [3] .symtab (SHT_SYMTAB=2, link=4(.strtab), info=first_global_sym, entsize=24)
        put_shdr(&mut img, sh_symtab, 2, 0, 0, symtab_off, symtab.len() as u64, 4, first_global_sym, 8, 24);
        // [4] .strtab (SHT_STRTAB=3)
        put_shdr(&mut img, sh_strtab, 3, 0, 0, strtab_off, strtab.len() as u64, 0, 0, 1, 0);
        // [5] .shstrtab (SHT_STRTAB=3)
        put_shdr(&mut img, sh_shstrtab, 3, 0, 0, shstrtab_off, shstrtab.len() as u64, 0, 0, 1, 0);
        debug_assert_eq!(img.len(), total_size);

        Ok(img)
    }

    /// Emit a relocatable Linux x86-64 ELF64 object file (`ET_REL`, `.o`) compatible with
    /// GNU `ld`, `lld`, `gcc`, `clang`, and `rustc`.
    ///
    /// - `exports` lists `(c_export_name, label)` emitted as `STB_GLOBAL | STT_FUNC` symbols.
    /// - All internal functions & runtime helpers are emitted as `STB_LOCAL | STT_FUNC` so
    ///   multiple Flint static archives link into the same host binary with zero collisions.
    pub fn build_object(asm: X64Asm, exports: &[(String, Label)]) -> Result<Vec<u8>, ElfError> {
        let mut export_entries: Vec<(String, u64)> = Vec::with_capacity(exports.len());
        let mut export_set: BTreeSet<(String, u64)> = BTreeSet::new();
        for (cname, lbl) in exports {
            let off = asm
                .label_offset(*lbl)
                .ok_or_else(|| ElfError(format!("exported label `{cname}` not bound")))?;
            export_entries.push((cname.clone(), off as u64));
            export_set.insert((cname.clone(), off as u64));
        }
        export_entries.sort_by(|a, b| a.0.cmp(&b.0));

        let mut local_entries: Vec<(String, u64)> = Vec::new();
        for (name, lbl) in &asm.symbols {
            if let Some(off) = asm.label_offset(*lbl) {
                if !export_set.contains(&(name.clone(), off as u64)) {
                    local_entries.push((name.clone(), off as u64));
                }
            }
        }

        let (code_bytes, rodata_bytes, imports, obj_relocs) =
            asm.finalize_object().map_err(ElfError)?;

        // Build `.symtab` & `.strtab` (strict ELF order: STN_UNDEF, all STB_LOCAL, all STB_GLOBAL)
        // [0] STN_UNDEF
        // [1] .text section symbol (STB_LOCAL | STT_SECTION = 0x03, shndx = 1)
        // [2] .rodata section symbol (STB_LOCAL | STT_SECTION = 0x03, shndx = 2)
        // [3 .. 3+local_entries.len()] local functions (STB_LOCAL | STT_FUNC = 0x02, shndx = 1)
        // [first_global .. first_global+exports] global exported functions (STB_GLOBAL | STT_FUNC = 0x12, shndx = 1)
        // [first_undef ..] undefined external imports (STB_GLOBAL | STT_NOTYPE = 0x10, shndx = 0)
        let mut strtab = vec![0u8];
        let mut symtab = Vec::new();

        // [0] STN_UNDEF
        symtab.extend_from_slice(&[0u8; 24]);
        // [1] .text section sym
        put_elf_sym(&mut symtab, 0, 0x03, 0, 1, 0, 0);
        // [2] .rodata section sym
        put_elf_sym(&mut symtab, 0, 0x03, 0, 2, 0, 0);
        let rodata_sec_sym_idx: u64 = 2;

        for (name, off) in &local_entries {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            put_elf_sym(&mut symtab, strx, 0x02, 0, 1, *off, 0);
        }
        let first_global_sym = (3 + local_entries.len()) as u32;

        for (name, off) in &export_entries {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            put_elf_sym(&mut symtab, strx, 0x12, 0, 1, *off, 0);
        }
        let first_undef_sym = (first_global_sym as usize + export_entries.len()) as u64;

        for imp in &imports {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(imp.as_bytes());
            strtab.push(0);
            put_elf_sym(&mut symtab, strx, 0x10, 0, 0, 0, 0);
        }

        // Build `.rela.text` (24 bytes per Elf64_Rela)
        let mut rela_text = Vec::with_capacity(obj_relocs.len() * 24);
        for r in &obj_relocs {
            let (sym_idx, r_type, addend): (u64, u64, i64) = match r.kind {
                X64ObjRelocKind::Pc32Rodata { rodata_off, next_delta } => {
                    (rodata_sec_sym_idx, R_X86_64_PC32, rodata_off as i64 - next_delta)
                }
                X64ObjRelocKind::GotPcRelImport { import_idx, next_delta } => {
                    (first_undef_sym + import_idx as u64, R_X86_64_GOTPCREL, -next_delta)
                }
            };
            put_u64(&mut rela_text, r.byte_off);
            put_u64(&mut rela_text, (sym_idx << 32) | r_type);
            rela_text.extend_from_slice(&addend.to_le_bytes());
        }

        // Section header string table (8 sections total: 0..7)
        // [0] ""
        // [1] ".text"
        // [2] ".rodata"
        // [3] ".rela.text"
        // [4] ".symtab"
        // [5] ".strtab"
        // [6] ".shstrtab"
        // [7] ".note.GNU-stack"
        let mut shstrtab = vec![0u8];
        let mut add_shname = |s: &str| -> u32 {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(s.as_bytes());
            shstrtab.push(0);
            off
        };
        let sh_text = add_shname(".text");
        let sh_rodata = add_shname(".rodata");
        let sh_rela_text = add_shname(".rela.text");
        let sh_symtab = add_shname(".symtab");
        let sh_strtab = add_shname(".strtab");
        let sh_shstrtab = add_shname(".shstrtab");
        let sh_gnu_stack = add_shname(".note.GNU-stack");

        // Layout
        let text_off = 64u64;
        let rodata_off = align_up(text_off + code_bytes.len() as u64, 16);
        let rela_off = align_up(rodata_off + rodata_bytes.len() as u64, 8);
        let symtab_off = align_up(rela_off + rela_text.len() as u64, 8);
        let strtab_off = symtab_off + symtab.len() as u64;
        let shstrtab_off = strtab_off + strtab.len() as u64;
        let shdr_off = align_up(shstrtab_off + shstrtab.len() as u64, 8);
        let num_shdrs = 8u16;
        let total_size = (shdr_off + (num_shdrs as u64) * 64) as usize;

        let mut img = Vec::with_capacity(total_size);
        // Elf64_Ehdr (64 bytes)
        img.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0]);
        img.extend_from_slice(&[0u8; 8]);
        put_u16(&mut img, ET_REL);
        put_u16(&mut img, EM_X86_64);
        put_u32(&mut img, 1); // EV_CURRENT
        put_u64(&mut img, 0); // e_entry
        put_u64(&mut img, 0); // e_phoff
        put_u64(&mut img, shdr_off);
        put_u32(&mut img, 0); // e_flags
        put_u16(&mut img, 64);
        put_u16(&mut img, 0); // e_phentsize
        put_u16(&mut img, 0); // e_phnum
        put_u16(&mut img, 64); // e_shentsize
        put_u16(&mut img, num_shdrs);
        put_u16(&mut img, 6); // e_shstrndx = .shstrtab

        debug_assert_eq!(img.len(), text_off as usize);
        img.extend_from_slice(&code_bytes);
        pad_abs(&mut img, rodata_off as usize);
        img.extend_from_slice(&rodata_bytes);
        pad_abs(&mut img, rela_off as usize);
        img.extend_from_slice(&rela_text);
        pad_abs(&mut img, symtab_off as usize);
        img.extend_from_slice(&symtab);
        debug_assert_eq!(img.len(), strtab_off as usize);
        img.extend_from_slice(&strtab);
        debug_assert_eq!(img.len(), shstrtab_off as usize);
        img.extend_from_slice(&shstrtab);
        pad_abs(&mut img, shdr_off as usize);

        // [0] SHT_NULL
        put_shdr(&mut img, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        // [1] .text
        put_shdr(&mut img, sh_text, 1, 0x6, 0, text_off, code_bytes.len() as u64, 0, 0, 16, 0);
        // [2] .rodata
        put_shdr(&mut img, sh_rodata, 1, 0x2, 0, rodata_off, rodata_bytes.len() as u64, 0, 0, 16, 0);
        // [3] .rela.text (SHT_RELA=4, SHF_INFO_LINK=0x40, link=4(.symtab), info=1(.text))
        put_shdr(&mut img, sh_rela_text, 4, 0x40, 0, rela_off, rela_text.len() as u64, 4, 1, 8, 24);
        // [4] .symtab (SHT_SYMTAB=2, link=5(.strtab), info=first_global_sym)
        put_shdr(&mut img, sh_symtab, 2, 0, 0, symtab_off, symtab.len() as u64, 5, first_global_sym, 8, 24);
        // [5] .strtab (SHT_STRTAB=3)
        put_shdr(&mut img, sh_strtab, 3, 0, 0, strtab_off, strtab.len() as u64, 0, 0, 1, 0);
        // [6] .shstrtab (SHT_STRTAB=3)
        put_shdr(&mut img, sh_shstrtab, 3, 0, 0, shstrtab_off, shstrtab.len() as u64, 0, 0, 1, 0);
        // [7] .note.GNU-stack (non-executable stack marker)
        put_shdr(&mut img, sh_gnu_stack, 1, 0, 0, shdr_off, 0, 0, 0, 1, 0);
        debug_assert_eq!(img.len(), total_size);

        Ok(img)
    }

    /// Emit a self-contained, loadable Linux x86-64 ELF64 shared object (`ET_DYN`, `.so`)
    /// compatible with `dlopen` / Python `ctypes.CDLL` with zero `gcc` or `ld`.
    ///
    /// - `exports` lists `(c_export_name, label)` emitted into `.dynsym` + SysV `.hash`.
    /// - All internal/runtime functions are omitted from `.dynsym` (only present as `STB_LOCAL`
    ///   in `.symtab`) so multiple Flint `.so` modules load into the same process with zero
    ///   symbol collisions.
    pub fn build_so(
        asm: X64Asm,
        exports: &[(String, Label)],
        soname: &str,
    ) -> Result<Vec<u8>, ElfError> {
        Self::build_so_with_links(asm, exports, soname, &[])
    }

    pub fn build_so_with_links(
        asm: X64Asm,
        exports: &[(String, Label)],
        soname: &str,
        extra_libs: &[String],
    ) -> Result<Vec<u8>, ElfError> {
        let imports = asm.imports.clone();

        // Resolve exported symbol offsets before `finalize` consumes `asm`.
        let mut export_entries: Vec<(String, u64)> = Vec::with_capacity(exports.len());
        let mut export_set: BTreeSet<(String, u64)> = BTreeSet::new();
        for (cname, lbl) in exports {
            let rel = asm
                .label_offset(*lbl)
                .ok_or_else(|| ElfError(format!("exported label `{cname}` not bound")))?;
            export_entries.push((cname.clone(), rel as u64));
            export_set.insert((cname.clone(), rel as u64));
        }
        export_entries.sort_by(|a, b| a.0.cmp(&b.0));

        // Resolve all function symbols for `.symtab` and size computation.
        let mut all_syms: Vec<(String, u64)> = Vec::with_capacity(asm.symbols.len());
        for (name, lbl) in &asm.symbols {
            if let Some(rel) = asm.label_offset(*lbl) {
                all_syms.push((name.clone(), rel as u64));
            }
        }
        all_syms.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        // Build `.dynstr`: "\0libc.so.6\0libdl.so.2\0<extra_libs...><soname>\0<exports...><imports...>"
        let mut dynstr = vec![0u8];
        let libc_str_off = dynstr.len() as u64;
        dynstr.extend_from_slice(b"libc.so.6\0");
        let libdl_str_off = dynstr.len() as u64;
        dynstr.extend_from_slice(b"libdl.so.2\0");
        let mut seen_libs: BTreeSet<String> = BTreeSet::new();
        seen_libs.insert("libc.so.6".to_string());
        seen_libs.insert("libdl.so.2".to_string());
        let mut extra_lib_offs: Vec<u64> = Vec::new();
        for lib in extra_libs {
            if !lib.is_empty() && seen_libs.insert(lib.clone()) {
                extra_lib_offs.push(dynstr.len() as u64);
                dynstr.extend_from_slice(lib.as_bytes());
                dynstr.push(0);
            }
        }
        let soname_str_off = if !soname.is_empty() {
            let off = dynstr.len() as u64;
            dynstr.extend_from_slice(soname.as_bytes());
            dynstr.push(0);
            Some(off)
        } else {
            None
        };

        let mut export_name_offs = Vec::with_capacity(export_entries.len());
        for (name, _) in &export_entries {
            export_name_offs.push(dynstr.len() as u32);
            dynstr.extend_from_slice(name.as_bytes());
            dynstr.push(0);
        }
        let mut import_name_offs = Vec::with_capacity(imports.len());
        for s in &imports {
            import_name_offs.push(dynstr.len() as u32);
            dynstr.extend_from_slice(s.as_bytes());
            dynstr.push(0);
        }

        // `.dynsym` layout: [0]=STN_UNDEF, [1..=exports.len()]=exports, [1+exports..]=imports
        let nsyms = 1 + export_entries.len() + imports.len();
        let dynsym_size = (nsyms * 24) as u64;

        // SysV `.hash`: nbucket, nchain, bucket[nbucket], chain[nchain]
        let nbucket = export_entries.len().max(1) as u32;
        let nchain = nsyms as u32;
        let mut buckets = vec![0u32; nbucket as usize];
        let mut chains = vec![0u32; nchain as usize];
        for (i, (name, _)) in export_entries.iter().enumerate() {
            let sym_idx = (i + 1) as u32;
            let b = (elf_sysv_hash(name.as_bytes()) % nbucket) as usize;
            chains[sym_idx as usize] = buckets[b];
            buckets[b] = sym_idx;
        }
        let mut hash_tbl = Vec::with_capacity((2 + nbucket as usize + nchain as usize) * 4);
        put_u32(&mut hash_tbl, nbucket);
        put_u32(&mut hash_tbl, nchain);
        for b in buckets {
            put_u32(&mut hash_tbl, b);
        }
        for c in chains {
            put_u32(&mut hash_tbl, c);
        }

        // Layout inside RX PT_LOAD (fileoff 0, base VA 0 for ET_DYN):
        //   0x000: Elf64_Ehdr (64)
        //   0x040: 4 * Elf64_Phdr (4 * 56 = 224)
        //   .hash (4-aligned)
        //   .dynsym (8-aligned)
        //   .dynstr
        //   .rela.dyn (8-aligned, 24 bytes per import)
        //   .text (16-aligned)
        //   .rodata (16-aligned)
        let phdr_off = 64u64;
        let num_phdrs = 4u16;
        let phdr_size = (num_phdrs as u64) * 56;

        let hash_off = align_up(phdr_off + phdr_size, 4);
        let dynsym_off = align_up(hash_off + hash_tbl.len() as u64, 8);
        let dynstr_off = dynsym_off + dynsym_size;
        let rela_off = align_up(dynstr_off + dynstr.len() as u64, 8);
        let rela_size = (imports.len() as u64) * 24;
        let text_off = align_up(rela_off + rela_size, 16);
        let text_len = asm.code.len() as u64;
        let rodata_off = align_up(text_off + text_len, 16);
        let rodata_len = asm.rodata.len() as u64;

        let rx_file_end = rodata_off + rodata_len;
        let rw_file_off = align_up(rx_file_end, PAGE_SIZE);
        let rw_va = rw_file_off; // Base VA = 0

        // Build `.dynamic` entries first to know exact size
        let mut dyn_pairs: Vec<(u64, u64)> = vec![
            (DT_NEEDED, libc_str_off),
            (DT_NEEDED, libdl_str_off),
        ];
        for &off in &extra_lib_offs {
            dyn_pairs.push((DT_NEEDED, off));
        }
        if let Some(off) = soname_str_off {
            dyn_pairs.push((DT_SONAME, off));
        }
        dyn_pairs.extend_from_slice(&[
            (DT_HASH, hash_off),
            (DT_STRTAB, dynstr_off),
            (DT_SYMTAB, dynsym_off),
            (DT_STRSZ, dynstr.len() as u64),
            (DT_SYMENT, 24),
        ]);
        if !imports.is_empty() {
            dyn_pairs.extend_from_slice(&[
                (DT_RELA, rela_off),
                (DT_RELASZ, rela_size),
                (DT_RELAENT, 24),
            ]);
        }
        dyn_pairs.push((DT_FLAGS, DF_BIND_NOW));
        dyn_pairs.push((DT_NULL, 0));

        let dynamic_va = rw_va;
        let dynamic_size = (dyn_pairs.len() as u64) * 16;
        let got_va = align_up(dynamic_va + dynamic_size, 8);
        let got_size = (imports.len() as u64) * 8;
        let rw_size = (got_va - rw_va) + got_size.max(8);

        let text_va = text_off;
        let rodata_va = rodata_off;

        let (code_bytes, rodata_bytes, _) = asm
            .finalize(text_va, rodata_va, got_va)
            .map_err(ElfError)?;

        // Compute symbol byte sizes
        let sym_size_at = |rel: u64| -> u64 {
            all_syms
                .iter()
                .find(|(_, r2)| *r2 > rel)
                .map(|(_, r2)| *r2)
                .unwrap_or(code_bytes.len() as u64)
                .saturating_sub(rel)
        };

        // Populate `.dynsym` (exports have st_shndx=1 (.text), imports have SHN_UNDEF=0)
        let mut dynsym = Vec::with_capacity(dynsym_size as usize);
        dynsym.extend_from_slice(&[0u8; 24]); // [0] STN_UNDEF
        for ((_, rel), name_off) in export_entries.iter().zip(export_name_offs) {
            let sz = sym_size_at(*rel);
            put_elf_sym(&mut dynsym, name_off, 0x12, 0, 1, text_va + *rel, sz);
        }
        for (name_off, sym) in import_name_offs.into_iter().zip(&imports) {
            put_elf_sym(&mut dynsym, name_off, import_st_info(sym), 0, 0, 0, 0);
        }

        // Populate `.rela.dyn`
        let mut rela = Vec::with_capacity(rela_size as usize);
        let first_import_sym = (1 + export_entries.len()) as u64;
        for i in 0..imports.len() {
            let slot_va = got_va + (i as u64) * 8;
            let sym_idx = first_import_sym + i as u64;
            put_u64(&mut rela, slot_va);
            put_u64(&mut rela, (sym_idx << 32) | R_X86_64_GLOB_DAT);
            put_u64(&mut rela, 0);
        }

        // Serialize `.dynamic`
        let mut dynamic = Vec::with_capacity(dynamic_size as usize);
        for (tag, val) in dyn_pairs {
            put_u64(&mut dynamic, tag);
            put_u64(&mut dynamic, val);
        }

        // Build non-alloc `.symtab` + `.strtab` (local internal fns + global exports)
        let mut strtab = vec![0u8];
        let mut symtab = Vec::new();
        symtab.extend_from_slice(&[0u8; 24]); // [0] STN_UNDEF
        let mut nlocal = 1u32;
        for (name, rel) in &all_syms {
            if !export_set.contains(&(name.clone(), *rel)) {
                let strx = strtab.len() as u32;
                strtab.extend_from_slice(name.as_bytes());
                strtab.push(0);
                put_elf_sym(&mut symtab, strx, 0x02, 0, 1, text_va + *rel, sym_size_at(*rel));
                nlocal += 1;
            }
        }
        let first_global_sym = nlocal;
        for (name, rel) in &export_entries {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            put_elf_sym(&mut symtab, strx, 0x12, 0, 1, text_va + *rel, sym_size_at(*rel));
        }

        // Section headers:
        // [0] SHT_NULL
        // [1] .text
        // [2] .rodata
        // [3] .dynsym
        // [4] .dynstr
        // [5] .dynamic
        // [6] .symtab
        // [7] .strtab
        // [8] .shstrtab
        let mut shstrtab = vec![0u8];
        let mut add_sh = |s: &str| -> u32 {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(s.as_bytes());
            shstrtab.push(0);
            off
        };
        let sh_text = add_sh(".text");
        let sh_rodata = add_sh(".rodata");
        let sh_dynsym = add_sh(".dynsym");
        let sh_dynstr = add_sh(".dynstr");
        let sh_dynamic = add_sh(".dynamic");
        let sh_symtab = add_sh(".symtab");
        let sh_strtab = add_sh(".strtab");
        let sh_shstrtab = add_sh(".shstrtab");

        let symtab_off = align_up(rw_file_off + rw_size, 8);
        let strtab_off = symtab_off + symtab.len() as u64;
        let shstrtab_off = strtab_off + strtab.len() as u64;
        let shdr_off = align_up(shstrtab_off + shstrtab.len() as u64, 8);
        let num_shdrs = 9u16;
        let total_size = (shdr_off + (num_shdrs as u64) * 64) as usize;

        let mut img = Vec::with_capacity(total_size);

        // 1. Elf64_Ehdr
        img.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0]);
        img.extend_from_slice(&[0u8; 8]);
        put_u16(&mut img, ET_DYN);
        put_u16(&mut img, EM_X86_64);
        put_u32(&mut img, 1); // EV_CURRENT
        put_u64(&mut img, 0); // e_entry
        put_u64(&mut img, phdr_off);
        put_u64(&mut img, shdr_off);
        put_u32(&mut img, 0); // e_flags
        put_u16(&mut img, 64);
        put_u16(&mut img, 56);
        put_u16(&mut img, num_phdrs);
        put_u16(&mut img, 64);
        put_u16(&mut img, num_shdrs);
        put_u16(&mut img, 8); // e_shstrndx (.shstrtab)

        // 2. Program headers (4 * 56 bytes)
        put_phdr(&mut img, PT_LOAD, PF_R | PF_X, 0, 0, rx_file_end, rx_file_end, PAGE_SIZE);
        put_phdr(&mut img, PT_LOAD, PF_R | PF_W, rw_file_off, rw_va, rw_size, rw_size, PAGE_SIZE);
        put_phdr(&mut img, PT_DYNAMIC, PF_R | PF_W, rw_file_off, dynamic_va, dynamic_size, dynamic_size, 8);
        put_phdr(&mut img, PT_GNU_STACK, PF_R | PF_W, 0, 0, 0, 0, 16);

        // 3. RX segment contents
        pad_abs(&mut img, hash_off as usize);
        img.extend_from_slice(&hash_tbl);
        pad_abs(&mut img, dynsym_off as usize);
        img.extend_from_slice(&dynsym);
        pad_abs(&mut img, dynstr_off as usize);
        img.extend_from_slice(&dynstr);
        pad_abs(&mut img, rela_off as usize);
        img.extend_from_slice(&rela);
        pad_abs(&mut img, text_off as usize);
        img.extend_from_slice(&code_bytes);
        pad_abs(&mut img, rodata_off as usize);
        img.extend_from_slice(&rodata_bytes);

        // 4. RW segment contents (.dynamic + zeroed .got)
        pad_abs(&mut img, rw_file_off as usize);
        img.extend_from_slice(&dynamic);

        // 5. `.symtab`, `.strtab`, `.shstrtab`, and section headers
        pad_abs(&mut img, symtab_off as usize);
        img.extend_from_slice(&symtab);
        debug_assert_eq!(img.len(), strtab_off as usize);
        img.extend_from_slice(&strtab);
        debug_assert_eq!(img.len(), shstrtab_off as usize);
        img.extend_from_slice(&shstrtab);
        pad_abs(&mut img, shdr_off as usize);

        // [0] SHT_NULL
        put_shdr(&mut img, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        // [1] .text
        put_shdr(&mut img, sh_text, 1, 0x6, text_va, text_off, text_len, 0, 0, 16, 0);
        // [2] .rodata
        put_shdr(&mut img, sh_rodata, 1, 0x2, rodata_va, rodata_off, rodata_len, 0, 0, 16, 0);
        // [3] .dynsym (SHT_DYNSYM=11, SHF_ALLOC=0x2, link=4(.dynstr), info=1, entsize=24)
        put_shdr(&mut img, sh_dynsym, 11, 0x2, dynsym_off, dynsym_off, dynsym_size, 4, 1, 8, 24);
        // [4] .dynstr (SHT_STRTAB=3, SHF_ALLOC=0x2)
        put_shdr(&mut img, sh_dynstr, 3, 0x2, dynstr_off, dynstr_off, dynstr.len() as u64, 0, 0, 1, 0);
        // [5] .dynamic (SHT_DYNAMIC=6, SHF_WRITE|SHF_ALLOC=0x3, link=4(.dynstr), entsize=16)
        put_shdr(&mut img, sh_dynamic, 6, 0x3, dynamic_va, rw_file_off, dynamic_size, 4, 0, 8, 16);
        // [6] .symtab (SHT_SYMTAB=2, link=7(.strtab), info=first_global_sym, entsize=24)
        put_shdr(&mut img, sh_symtab, 2, 0, 0, symtab_off, symtab.len() as u64, 7, first_global_sym, 8, 24);
        // [7] .strtab (SHT_STRTAB=3)
        put_shdr(&mut img, sh_strtab, 3, 0, 0, strtab_off, strtab.len() as u64, 0, 0, 1, 0);
        // [8] .shstrtab (SHT_STRTAB=3)
        put_shdr(&mut img, sh_shstrtab, 3, 0, 0, shstrtab_off, shstrtab.len() as u64, 0, 0, 1, 0);
        debug_assert_eq!(img.len(), total_size);

        Ok(img)
    }
}

fn elf_sysv_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &b in name {
        h = (h << 4).wrapping_add(b as u32);
        let g = h & 0xF000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

fn put_elf_sym(
    buf: &mut Vec<u8>,
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
) {
    put_u32(buf, st_name);
    buf.push(st_info);
    buf.push(st_other);
    put_u16(buf, st_shndx);
    put_u64(buf, st_value);
    put_u64(buf, st_size);
}

#[allow(clippy::too_many_arguments)]
fn put_shdr(
    buf: &mut Vec<u8>,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
) {
    put_u32(buf, sh_name);
    put_u32(buf, sh_type);
    put_u64(buf, sh_flags);
    put_u64(buf, sh_addr);
    put_u64(buf, sh_offset);
    put_u64(buf, sh_size);
    put_u32(buf, sh_link);
    put_u32(buf, sh_info);
    put_u64(buf, sh_addralign);
    put_u64(buf, sh_entsize);
}

#[allow(clippy::too_many_arguments)]
fn put_phdr(
    buf: &mut Vec<u8>,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    put_u32(buf, p_type);
    put_u32(buf, p_flags);
    put_u64(buf, p_offset);
    put_u64(buf, p_vaddr);
    put_u64(buf, p_vaddr); // p_paddr
    put_u64(buf, p_filesz);
    put_u64(buf, p_memsz);
    put_u64(buf, p_align);
}

fn put_u16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}
fn pad_abs(b: &mut Vec<u8>, target: usize) {
    debug_assert!(b.len() <= target);
    b.resize(target, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::{RAX, RBP, RDI, RSI, RSP};
    use std::process::Command;

    #[test]
    fn emit_valid_linux_x86_64_elf_with_dlopen_and_socket_imports() {
        let mut a = X64Asm::new();
        let libcuda = a.add_cstr("libcuda.so.1");
        let start = a.new_label("_start");
        a.bind(start);
        a.xor_reg(RBP, RBP);
        a.and_imm32(RSP, -16);
        a.lea_rip_rodata(RDI, libcuda);
        a.mov_imm64(RSI, 1); // RTLD_LAZY
        a.call_import("dlopen");
        a.mov_imm64(RDI, 0);
        a.mov_imm64(RAX, 60); // SYS_exit
        a.syscall();

        let elf = Elf64Builder::build(a, start).expect("build elf64");
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert_eq!(elf[4], 2); // 64-bit
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), EM_X86_64);

        let path = std::env::temp_dir().join("flint_test_x86_64.elf");
        std::fs::write(&path, &elf).unwrap();

        let out = Command::new("file").arg(&path).output().expect("file");
        let desc = String::from_utf8_lossy(&out.stdout);
        assert!(
            desc.contains("ELF 64-bit LSB executable") && desc.contains("x86-64"),
            "unexpected `file` output: {desc}"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn emit_valid_linux_x86_64_shared_object() {
        let mut a = X64Asm::new();
        let add_lbl = a.new_label("add_u64");
        a.add_symbol("add_u64", add_lbl);
        a.bind(add_lbl);
        a.mov_reg(RAX, RDI);
        a.add_reg(RAX, RSI);
        a.ret();

        let exports = vec![("add_u64".to_string(), add_lbl)];
        let so = Elf64Builder::build_so(a, &exports, "_flint_test.so").expect("build elf64 so");
        assert_eq!(&so[0..4], b"\x7fELF");
        assert_eq!(so[4], 2);
        assert_eq!(u16::from_le_bytes([so[16], so[17]]), ET_DYN);
        assert_eq!(u16::from_le_bytes([so[18], so[19]]), EM_X86_64);

        let path = std::env::temp_dir().join("flint_test_x86_64.so");
        std::fs::write(&path, &so).unwrap();

        let out = Command::new("file").arg(&path).output().expect("file");
        let desc = String::from_utf8_lossy(&out.stdout);
        assert!(
            desc.contains("ELF 64-bit LSB shared object") && desc.contains("x86-64"),
            "unexpected `file` output: {desc}"
        );

        let _ = std::fs::remove_file(&path);
    }
}
