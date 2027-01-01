//! Linux ELF64 dynamic executables, for any machine: links `libc.so.6` and `libdl.so.2` via
//! `.dynamic` + `.rela.dyn` (`GLOB_DAT`), with zero `gcc`, zero `as`, zero `ld`, and zero `crt1.o`.

use std::collections::BTreeSet;

const BASE_VA: u64 = 0x0040_0000;

const ET_EXEC: u16 = 2;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const PT_PHDR: u32 = 6;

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
const DT_FLAGS: u64 = 30;
const DF_BIND_NOW: u64 = 0x8;

/// What an ELF executable says of the machine it is for.
pub struct ElfMachine {
    pub machine: u16,
    /// The dynamic loader's path, ending in a NUL.
    pub interp: &'static [u8],
    /// The largest page the machine's kernels use: segments are this far apart.
    pub page: u64,
    /// The relocation that writes an imported symbol's address into its GOT slot.
    pub glob_dat: u64,
}

pub const X86_64: ElfMachine = ElfMachine {
    machine: 62,
    interp: b"/lib64/ld-linux-x86-64.so.2\0",
    page: 0x1000,
    glob_dat: 6,
};

pub const AARCH64: ElfMachine = ElfMachine {
    machine: 183,
    interp: b"/lib/ld-linux-aarch64.so.1\0",
    page: 0x1_0000,
    glob_dat: 1025,
};

/// An import with this prefix is not a function. It is a weak symbol that no library has, so the
/// loader writes 0 in its GOT slot, and the program uses the slot as a writable word.
pub const FLAG_PREFIX: &str = "__flint_flag_";

/// The ELF `st_info` of an import: `STB_WEAK` for a flag word, `STB_GLOBAL` for a function.
pub fn import_st_info(sym: &str) -> u8 {
    if sym.starts_with(FLAG_PREFIX) { 0x22 } else { 0x12 }
}

/// An assembled program that is not yet placed in memory.
pub struct ElfExe<'a> {
    pub imports: &'a [String],
    pub extra_libs: &'a [String],
    pub text_len: usize,
    pub rodata_len: usize,
    /// Byte offset of the entry point in `.text`.
    pub entry: u64,
    /// Function names with their byte offsets in `.text`.
    pub symbols: Vec<(String, u64)>,
}

/// `.text` and `.rodata`, given the addresses of `.text`, `.rodata` and the GOT.
pub type Placed = Result<(Vec<u8>, Vec<u8>), String>;

pub fn build_exe(
    m: &ElfMachine,
    exe: ElfExe<'_>,
    finalize: impl FnOnce(u64, u64, u64) -> Placed,
) -> Result<Vec<u8>, String> {
    let interp = m.interp;

    // Build `.dynstr`: "\0libc.so.6\0libdl.so.2\0<extra libs...><imports...>"
    let mut dynstr = vec![0u8];
    let libc_str_off = dynstr.len() as u64;
    dynstr.extend_from_slice(b"libc.so.6\0");
    let libdl_str_off = dynstr.len() as u64;
    dynstr.extend_from_slice(b"libdl.so.2\0");

    let mut seen_libs: BTreeSet<String> = BTreeSet::new();
    seen_libs.insert("libc.so.6".to_string());
    seen_libs.insert("libdl.so.2".to_string());
    let mut extra_lib_offs: Vec<u64> = Vec::new();
    for lib in exe.extra_libs {
        if !lib.is_empty() && seen_libs.insert(lib.clone()) {
            extra_lib_offs.push(dynstr.len() as u64);
            dynstr.extend_from_slice(lib.as_bytes());
            dynstr.push(0);
        }
    }

    let mut sym_name_offs = Vec::with_capacity(exe.imports.len());
    for s in exe.imports {
        sym_name_offs.push(dynstr.len() as u32);
        dynstr.extend_from_slice(s.as_bytes());
        dynstr.push(0);
    }

    // `.dynsym`: index 0 is STN_UNDEF (24 zero bytes), then 1 entry per import
    let nsyms = 1 + exe.imports.len();
    let mut dynsym = Vec::with_capacity(nsyms * 24);
    dynsym.extend_from_slice(&[0u8; 24]);
    for (name_off, sym) in sym_name_offs.into_iter().zip(exe.imports) {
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
    let rela_size = (exe.imports.len() as u64) * 24;
    let text_off = align_up(rela_off + rela_size, 16);
    let text_len = exe.text_len as u64;
    let rodata_off = align_up(text_off + text_len, 16);
    let rodata_len = exe.rodata_len as u64;

    let rx_file_end = rodata_off + rodata_len;
    let rw_file_off = align_up(rx_file_end, m.page);
    let rw_va = BASE_VA + rw_file_off;

    // Layout inside RW PT_LOAD:
    //   .dynamic ((12 + extra_lib_offs.len()) * 16 bytes)
    //   .got (one per import, 8 bytes)
    let dynamic_va = rw_va;
    let dynamic_entries = 12u64 + (extra_lib_offs.len() as u64);
    let dynamic_size = dynamic_entries * 16;
    let got_va = align_up(dynamic_va + dynamic_size, 8);
    let got_size = (exe.imports.len() as u64) * 8;
    let rw_size = (got_va - rw_va) + got_size.max(8);

    // Finalize the machine code with exact virtual addresses.
    let text_va = BASE_VA + text_off;
    let rodata_va = BASE_VA + rodata_off;
    let entry_va = text_va + exe.entry;

    // Resolve ELF64 `.symtab`/`.strtab` function symbols.
    let mut raw_syms = exe.symbols;
    raw_syms.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let (code_bytes, rodata_bytes) = finalize(text_va, rodata_va, got_va)?;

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

    // Build `.rela.dyn`: one `GLOB_DAT` per GOT slot
    let mut rela = Vec::with_capacity(rela_size as usize);
    for i in 0..exe.imports.len() {
        let slot_va = got_va + (i as u64) * 8;
        let sym_idx = (i + 1) as u64; // 0 is STN_UNDEF
        put_u64(&mut rela, slot_va);
        put_u64(&mut rela, (sym_idx << 32) | m.glob_dat);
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
    put_u16(&mut img, m.machine);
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
        m.page,
    );
    put_phdr(
        &mut img,
        PT_LOAD,
        PF_R | PF_W,
        rw_file_off,
        rw_va,
        rw_size,
        rw_size,
        m.page,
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

pub fn put_elf_sym(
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
pub fn put_shdr(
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
pub fn put_phdr(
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

pub fn put_u16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_le_bytes());
}
pub fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
pub fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
pub fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}
pub fn pad_abs(b: &mut Vec<u8>, target: usize) {
    debug_assert!(b.len() <= target);
    b.resize(target, 0);
}
