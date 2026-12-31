//! Self-contained macOS ARM64 Mach-O executable emitter with:
//! - `LC_DYLD_CHAINED_FIXUPS` for dynamic imports from `/usr/lib/libSystem.B.dylib`
//! - Built-in ad-hoc SHA-256 `LC_CODE_SIGNATURE` (no `clang`, no `ld`, no `codesign`).

use crate::enc::{Arm64ObjRelocKind, Asm, Label};
use flint_core::Sha256;
use std::collections::{BTreeMap, BTreeSet};

const PAGE_SIZE: u64 = 0x4000; // 16 KiB Apple Silicon page
const CS_PAGE_SIZE: usize = 0x1000; // 4 KiB code-signing page
const TEXT_VMADDR: u64 = 0x0000_0001_0000_0000;

// Mach-O constants
const MH_MAGIC_64: u32 = 0xFEED_FACF;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
const MH_OBJECT: u32 = 1;
const MH_EXECUTE: u32 = 2;
const MH_DYLIB: u32 = 6;
const MH_NOUNDEFS: u32 = 0x1;
const MH_DYLDLINK: u32 = 0x4;
const MH_TWOLEVEL: u32 = 0x80;
const MH_NO_REEXPORTED_DYLIBS: u32 = 0x0010_0000;
const MH_PIE: u32 = 0x0020_0000;

const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x02;
const LC_DYSYMTAB: u32 = 0x0B;
const LC_LOAD_DYLIB: u32 = 0x0C;
const LC_ID_DYLIB: u32 = 0x0D;
const LC_LOAD_DYLINKER: u32 = 0x0E;
const LC_UUID: u32 = 0x1B;
const LC_CODE_SIGNATURE: u32 = 0x1D;
const LC_MAIN: u32 = 0x8000_0028;
const LC_BUILD_VERSION: u32 = 0x32;
const LC_DYLD_EXPORTS_TRIE: u32 = 0x8000_0033;
const LC_DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;

const SG_READ_ONLY: u32 = 0x10;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;
const S_NON_LAZY_SYMBOL_POINTERS: u32 = 0x6;

// Chained fixups
const DYLD_CHAINED_IMPORT: u32 = 1;
const DYLD_CHAINED_PTR_64: u16 = 2;
const DYLD_CHAINED_PTR_64_OFFSET: u16 = 6;
const DYLD_CHAINED_PTR_START_NONE: u16 = 0xFFFF;

// Code signature
const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
const CSSLOT_CODEDIRECTORY: u32 = 0;
const CS_ADHOC: u32 = 0x0000_0002;
const CS_LINKER_SIGNED: u32 = 0x0002_0000;
const CS_EXECSEG_MAIN_BINARY: u64 = 0x1;

#[derive(Debug)]
pub struct MachOError(pub String);

impl std::fmt::Display for MachOError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MachOError: {}", self.0)
    }
}

impl std::error::Error for MachOError {}

pub struct MachOBuilder;

impl MachOBuilder {
    /// Emit a complete, executable, ad-hoc-signed macOS ARM64 Mach-O binary.
    pub fn build(
        asm: Asm,
        entry_label: Label,
        ident: &str,
    ) -> Result<Vec<u8>, MachOError> {
        Self::build_with_links(asm, entry_label, ident, &[])
    }

    /// Emit a complete, executable, ad-hoc-signed macOS ARM64 Mach-O binary linking
    /// `/usr/lib/libSystem.B.dylib` plus any extra frameworks/dylibs in `extra_dylibs`.
    pub fn build_with_links(
        mut asm: Asm,
        entry_label: Label,
        ident: &str,
        extra_dylibs: &[String],
    ) -> Result<Vec<u8>, MachOError> {
        let has_imports = !asm.imports.is_empty();

        // Deduplicate LC_LOAD_DYLIB list starting with `/usr/lib/libSystem.B.dylib`.
        let mut dylib_paths: Vec<Vec<u8>> = Vec::with_capacity(1 + extra_dylibs.len());
        let mut seen_dylibs: BTreeSet<String> = BTreeSet::new();
        let sys_path = "/usr/lib/libSystem.B.dylib".to_string();
        seen_dylibs.insert(sys_path.clone());
        let mut sys_bytes = sys_path.into_bytes();
        sys_bytes.push(0);
        dylib_paths.push(sys_bytes);
        for d in extra_dylibs {
            if !d.is_empty() && seen_dylibs.insert(d.clone()) {
                let mut b = d.as_bytes().to_vec();
                b.push(0);
                dylib_paths.push(b);
            }
        }
        let use_flat_lookup = dylib_paths.len() > 1;

        // Compute exact header + load command size before laying out `__text`.
        let dylinker_path = b"/usr/lib/dyld\0";
        let dylinker_cmdsize = align_up(12 + dylinker_path.len(), 8);

        let dylib_cmdsizes: Vec<usize> = dylib_paths
            .iter()
            .map(|p| align_up(24 + p.len(), 8))
            .collect();
        let all_dylibs_cmdsize: usize = dylib_cmdsizes.iter().sum();

        // Load commands:
        // 0: LC_SEGMENT_64 __PAGEZERO (72)
        // 1: LC_SEGMENT_64 __TEXT + 2 sections (__text, __const) (72 + 2*80 = 232)
        // 2: LC_SEGMENT_64 __DATA_CONST + 1 section (__got) (72 + 80 = 152)  [if has_imports]
        // 3: LC_SEGMENT_64 __LINKEDIT (72)
        // 4: LC_DYLD_CHAINED_FIXUPS (16) [if has_imports]
        // 5: LC_DYLD_EXPORTS_TRIE (16)
        // 6: LC_SYMTAB (24)
        // 7: LC_DYSYMTAB (80)
        // 8: LC_LOAD_DYLINKER
        // 9: LC_UUID (24)
        // 10: LC_BUILD_VERSION (24)
        // 11: LC_MAIN (24)
        // 12..: LC_LOAD_DYLIB (libSystem.B.dylib + extra frameworks/dylibs)
        // last: LC_CODE_SIGNATURE (16)
        let ncmds: u32 = (if has_imports { 13 } else { 11 }) + (dylib_paths.len() as u32);
        let sizeofcmds: usize = 72
            + (72 + 2 * 80)
            + if has_imports { 72 + 80 } else { 0 }
            + 72
            + if has_imports { 16 } else { 0 }
            + 16
            + 24
            + 80
            + dylinker_cmdsize
            + 24
            + 24
            + 24
            + all_dylibs_cmdsize
            + 16;

        let mach_header_size = 32usize;
        let text_fileoff = align_up(mach_header_size + sizeofcmds, 16);
        let text_size = asm.predicted_text_size();
        let rodata_fileoff = align_up(text_fileoff + text_size, 16);
        let rodata_size = asm.rodata.len();

        let text_seg_size = align_up_u64((rodata_fileoff + rodata_size) as u64, PAGE_SIZE);
        let data_const_vmaddr = TEXT_VMADDR + text_seg_size;
        let data_const_fileoff = text_seg_size;
        let data_const_seg_size = if has_imports { PAGE_SIZE } else { 0 };

        let linkedit_vmaddr = data_const_vmaddr + data_const_seg_size;
        let linkedit_fileoff = data_const_fileoff + data_const_seg_size;

        // Finalize machine code with exact virtual addresses.
        let text_vmaddr = TEXT_VMADDR + text_fileoff as u64;
        let rodata_vmaddr = TEXT_VMADDR + rodata_fileoff as u64;
        let got_vmaddr = data_const_vmaddr;

        let entry_rel = asm
            .label_byte_offset(entry_label)
            .ok_or_else(|| MachOError("entry label not bound".to_string()))?;
        let entryoff = (text_fileoff + entry_rel) as u64;

        let imports = asm.imports.clone();
        let rodata = asm.rodata.clone();
        // Resolve Mach-O LC_SYMTAB local function symbols before `finalize` consumes `asm`.
        let mut sym_entries: Vec<(String, u64)> = Vec::with_capacity(asm.symbols.len());
        for (name, lbl) in &asm.symbols {
            if let Some(rel) = asm.label_byte_offset(*lbl) {
                sym_entries.push((format!("_{name}"), text_vmaddr + rel as u64));
            }
        }
        sym_entries.sort_by_key(|(_, addr)| *addr);

        let code_bytes = asm
            .finalize(text_vmaddr, rodata_vmaddr, got_vmaddr)
            .map_err(MachOError)?;
        debug_assert_eq!(code_bytes.len(), text_size);

        // Build `__LINKEDIT` payloads (fixups + exports trie + LC_SYMTAB nlist_64 + strtab).
        let fixups_blob = if has_imports {
            build_chained_fixups(&imports, data_const_fileoff, false, use_flat_lookup)
        } else {
            Vec::new()
        };
        let exports_blob = vec![0u8; 8]; // valid empty trie (terminal size 0, 0 children)

        let mut linkedit = Vec::new();
        let fixups_fileoff = linkedit_fileoff as usize + linkedit.len();
        let fixups_size = fixups_blob.len();
        linkedit.extend_from_slice(&fixups_blob);
        pad_to(&mut linkedit, 8);

        let exports_fileoff = linkedit_fileoff as usize + linkedit.len();
        let exports_size = exports_blob.len();
        linkedit.extend_from_slice(&exports_blob);
        pad_to(&mut linkedit, 8);

        let symoff = linkedit_fileoff as usize + linkedit.len();
        let nsyms = sym_entries.len() as u32;
        let mut strtab: Vec<u8> = vec![0x20, 0x00]; // macOS dyld convention: leading " \0"
        for (name, addr) in &sym_entries {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            // nlist_64 (16 bytes): n_strx(4), n_type(1)=N_SECT(0x0E), n_sect(1)=1(__text), n_desc(2)=0, n_value(8)
            put_u32(&mut linkedit, strx);
            linkedit.push(0x0E); // N_SECT (local)
            linkedit.push(1);    // section 1 = __TEXT,__text
            linkedit.extend_from_slice(&0u16.to_le_bytes());
            put_u64(&mut linkedit, *addr);
        }
        pad_to(&mut linkedit, 8);

        let stroff = linkedit_fileoff as usize + linkedit.len();
        while strtab.len() % 8 != 0 {
            strtab.push(0);
        }
        let strsize = strtab.len();
        linkedit.extend_from_slice(&strtab);
        pad_to(&mut linkedit, 16);

        let codesig_fileoff = linkedit_fileoff as usize + linkedit.len();

        // Precompute exact code signature size so __LINKEDIT filesize/vmsize are exact BEFORE hashing!
        let codesig_size = predicted_codesig_size(codesig_fileoff, ident);
        let linkedit_filesize = (linkedit.len() + codesig_size) as u64;
        let linkedit_vmsize = align_up_u64(linkedit_filesize, PAGE_SIZE);

        // Deterministic UUID from code + rodata (parallelized for large binaries).
        let uuid = {
            let d = if code_bytes.len() >= 256 * 1024 {
                let threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .clamp(1, 8);
                let chunk_sz = code_bytes.len().div_ceil(threads);
                let chunk_digests: Vec<[u8; 32]> = std::thread::scope(|s| {
                    let handles: Vec<_> = code_bytes
                        .chunks(chunk_sz)
                        .map(|ch| s.spawn(move || Sha256::digest(ch)))
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut h = Sha256::new();
                for cd in &chunk_digests {
                    h.update(cd);
                }
                h.update(&rodata);
                h.finalize()
            } else {
                let mut h = Sha256::new();
                h.update(&code_bytes);
                h.update(&rodata);
                h.finalize()
            };
            let mut u = [0u8; 16];
            u.copy_from_slice(&d[..16]);
            u[6] = (u[6] & 0x0F) | 0x40;
            u[8] = (u[8] & 0x3F) | 0x80;
            u
        };

        // Assemble image up to `codesig_fileoff`.
        let mut img = Vec::with_capacity(codesig_fileoff + codesig_size);

        // 1. Mach-O header (32 bytes)
        put_u32(&mut img, MH_MAGIC_64);
        put_u32(&mut img, CPU_TYPE_ARM64);
        put_u32(&mut img, CPU_SUBTYPE_ARM64_ALL);
        put_u32(&mut img, MH_EXECUTE);
        put_u32(&mut img, ncmds);
        put_u32(&mut img, sizeofcmds as u32);
        let mh_flags = if use_flat_lookup {
            MH_DYLDLINK | MH_PIE
        } else {
            MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
        };
        put_u32(&mut img, mh_flags);
        put_u32(&mut img, 0);

        // 2. Load commands
        // LC_SEGMENT_64 __PAGEZERO
        put_segment(&mut img, "__PAGEZERO", 0, TEXT_VMADDR, 0, 0, 0, 0, 0, 0);

        // LC_SEGMENT_64 __TEXT + __text + __const
        put_segment(
            &mut img,
            "__TEXT",
            TEXT_VMADDR,
            text_seg_size,
            0,
            text_seg_size,
            5,
            5,
            2,
            0,
        );
        put_section(
            &mut img,
            "__text",
            "__TEXT",
            text_vmaddr,
            text_size as u64,
            text_fileoff as u32,
            4,
            S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
        );
        put_section(
            &mut img,
            "__const",
            "__TEXT",
            rodata_vmaddr,
            rodata_size as u64,
            rodata_fileoff as u32,
            4,
            0,
        );

        // LC_SEGMENT_64 __DATA_CONST + __got
        if has_imports {
            put_segment(
                &mut img,
                "__DATA_CONST",
                data_const_vmaddr,
                data_const_seg_size,
                data_const_fileoff,
                data_const_seg_size,
                3,
                3,
                1,
                SG_READ_ONLY,
            );
            put_section(
                &mut img,
                "__got",
                "__DATA_CONST",
                got_vmaddr,
                (imports.len() * 8) as u64,
                data_const_fileoff as u32,
                3,
                S_NON_LAZY_SYMBOL_POINTERS,
            );
        }

        // LC_SEGMENT_64 __LINKEDIT
        put_segment(
            &mut img,
            "__LINKEDIT",
            linkedit_vmaddr,
            linkedit_vmsize,
            linkedit_fileoff,
            linkedit_filesize,
            1,
            1,
            0,
            0,
        );

        // LC_DYLD_CHAINED_FIXUPS
        if has_imports {
            put_u32(&mut img, LC_DYLD_CHAINED_FIXUPS);
            put_u32(&mut img, 16);
            put_u32(&mut img, fixups_fileoff as u32);
            put_u32(&mut img, fixups_size as u32);
        }

        // LC_DYLD_EXPORTS_TRIE
        put_u32(&mut img, LC_DYLD_EXPORTS_TRIE);
        put_u32(&mut img, 16);
        put_u32(&mut img, exports_fileoff as u32);
        put_u32(&mut img, exports_size as u32);

        // LC_SYMTAB
        put_u32(&mut img, LC_SYMTAB);
        put_u32(&mut img, 24);
        put_u32(&mut img, symoff as u32);
        put_u32(&mut img, nsyms);
        put_u32(&mut img, stroff as u32);
        put_u32(&mut img, strsize as u32);

        // LC_DYSYMTAB (80 bytes: ilocalsym=0, nlocalsym=nsyms, rest 0)
        put_u32(&mut img, LC_DYSYMTAB);
        put_u32(&mut img, 80);
        put_u32(&mut img, 0);     // ilocalsym
        put_u32(&mut img, nsyms); // nlocalsym
        for _ in 0..16 {
            put_u32(&mut img, 0);
        }

        // LC_LOAD_DYLINKER
        put_u32(&mut img, LC_LOAD_DYLINKER);
        put_u32(&mut img, dylinker_cmdsize as u32);
        put_u32(&mut img, 12);
        img.extend_from_slice(dylinker_path);
        pad_to(&mut img, 8);

        // LC_UUID
        put_u32(&mut img, LC_UUID);
        put_u32(&mut img, 24);
        img.extend_from_slice(&uuid);

        // LC_BUILD_VERSION (macOS 14.0 minos/sdk, 0 tools)
        put_u32(&mut img, LC_BUILD_VERSION);
        put_u32(&mut img, 24);
        put_u32(&mut img, 1); // PLATFORM_MACOS
        put_u32(&mut img, 0x000E_0000); // minos 14.0.0
        put_u32(&mut img, 0x000E_0000); // sdk 14.0.0
        put_u32(&mut img, 0); // ntools

        // LC_MAIN
        put_u32(&mut img, LC_MAIN);
        put_u32(&mut img, 24);
        put_u64(&mut img, entryoff);
        put_u64(&mut img, 0);

        // LC_LOAD_DYLIB (/usr/lib/libSystem.B.dylib + extra frameworks/dylibs)
        for (i, (dpath, &dcmdsz)) in dylib_paths.iter().zip(dylib_cmdsizes.iter()).enumerate() {
            put_u32(&mut img, LC_LOAD_DYLIB);
            put_u32(&mut img, dcmdsz as u32);
            put_u32(&mut img, 24); // name offset
            put_u32(&mut img, 2); // timestamp
            put_u32(&mut img, if i == 0 { 0x054C_0000 } else { 0x0001_0000 }); // current_version
            put_u32(&mut img, 0x0001_0000); // compat_version 1.0.0
            img.extend_from_slice(dpath);
            pad_to(&mut img, 8);
        }

        // LC_CODE_SIGNATURE
        put_u32(&mut img, LC_CODE_SIGNATURE);
        put_u32(&mut img, 16);
        put_u32(&mut img, codesig_fileoff as u32);
        put_u32(&mut img, codesig_size as u32);

        debug_assert_eq!(img.len(), mach_header_size + sizeofcmds);

        // 3. __TEXT section contents
        pad_to_abs(&mut img, text_fileoff);
        img.extend_from_slice(&code_bytes);
        pad_to_abs(&mut img, rodata_fileoff);
        img.extend_from_slice(&rodata);
        pad_to_abs(&mut img, text_seg_size as usize);

        // 4. __DATA_CONST (__got with DYLD_CHAINED_PTR_64 bind entries)
        if has_imports {
            debug_assert_eq!(img.len(), data_const_fileoff as usize);
            for (i, _) in imports.iter().enumerate() {
                let next: u64 = if i + 1 < imports.len() { 2 } else { 0 }; // 2 * 4 = 8 bytes
                let bind_word: u64 = (1u64 << 63) | (next << 51) | (i as u64);
                put_u64(&mut img, bind_word);
            }
            pad_to_abs(&mut img, linkedit_fileoff as usize);
        }

        // 5. __LINKEDIT payloads before code signature
        debug_assert_eq!(img.len(), linkedit_fileoff as usize);
        img.extend_from_slice(&linkedit);
        debug_assert_eq!(img.len(), codesig_fileoff);

        // 6. Ad-hoc SHA-256 CodeDirectory signature (big-endian!)
        let codesig = build_adhoc_codesig(&img, ident, text_seg_size, CS_EXECSEG_MAIN_BINARY);
        debug_assert_eq!(codesig.len(), codesig_size);
        img.extend_from_slice(&codesig);

        Ok(img)
    }

    /// Emit a self-contained, ad-hoc-signed macOS ARM64 Mach-O dynamic library (`MH_DYLIB`,
    /// `.dylib`) loadable via `dlopen` / Python `ctypes.CDLL` with zero external linker or
    /// `codesign` invocation.
    ///
    /// - `exports` lists `(c_export_name, label)` pairs exported as `_<name>` in both
    ///   `LC_DYLD_EXPORTS_TRIE` and `LC_SYMTAB`/`LC_DYSYMTAB`.
    /// - All internal/runtime symbols are emitted as local-only `N_SECT` entries so multiple
    ///   Flint `.dylib` modules can be loaded into the same process with zero symbol collisions.
    pub fn build_dylib(
        asm: Asm,
        exports: &[(String, Label)],
        install_name: &str,
    ) -> Result<Vec<u8>, MachOError> {
        Self::build_dylib_with_links(asm, exports, install_name, &[])
    }

    pub fn build_dylib_with_links(
        mut asm: Asm,
        exports: &[(String, Label)],
        install_name: &str,
        extra_dylibs: &[String],
    ) -> Result<Vec<u8>, MachOError> {
        let has_imports = !asm.imports.is_empty();

        let id_name = if install_name.is_empty() {
            "@rpath/libflint.dylib"
        } else {
            install_name
        };
        let mut id_bytes = id_name.as_bytes().to_vec();
        id_bytes.push(0);
        let id_cmdsize = align_up(24 + id_bytes.len(), 8);

        let mut dylib_paths: Vec<Vec<u8>> = Vec::with_capacity(1 + extra_dylibs.len());
        let mut seen_dylibs: BTreeSet<String> = BTreeSet::new();
        let sys_path = "/usr/lib/libSystem.B.dylib".to_string();
        seen_dylibs.insert(sys_path.clone());
        let mut sys_bytes = sys_path.into_bytes();
        sys_bytes.push(0);
        dylib_paths.push(sys_bytes);
        for d in extra_dylibs {
            if !d.is_empty() && seen_dylibs.insert(d.clone()) {
                let mut b = d.as_bytes().to_vec();
                b.push(0);
                dylib_paths.push(b);
            }
        }
        let use_flat_lookup = dylib_paths.len() > 1;
        let dylib_cmdsizes: Vec<usize> = dylib_paths
            .iter()
            .map(|p| align_up(24 + p.len(), 8))
            .collect();
        let all_dylibs_cmdsize: usize = dylib_cmdsizes.iter().sum();

        // Load commands for MH_DYLIB:
        //  0: LC_SEGMENT_64 __TEXT + 2 sections (__text, __const) (72 + 2*80 = 232)
        //  1: LC_SEGMENT_64 __DATA_CONST + 1 section (__got) (72 + 80 = 152) [if has_imports]
        //  2: LC_SEGMENT_64 __LINKEDIT (72)
        //  3: LC_ID_DYLIB
        //  4: LC_DYLD_CHAINED_FIXUPS (16) [if has_imports]
        //  5: LC_DYLD_EXPORTS_TRIE (16)
        //  6: LC_SYMTAB (24)
        //  7: LC_DYSYMTAB (80)
        //  8: LC_UUID (24)
        //  9: LC_BUILD_VERSION (24)
        // 10..: LC_LOAD_DYLIB (/usr/lib/libSystem.B.dylib + extra frameworks/dylibs)
        // last: LC_CODE_SIGNATURE (16)
        let ncmds: u32 = (if has_imports { 11 } else { 9 }) + (dylib_paths.len() as u32);
        let sizeofcmds: usize = (72 + 2 * 80)
            + if has_imports { 72 + 80 } else { 0 }
            + 72
            + id_cmdsize
            + if has_imports { 16 } else { 0 }
            + 16
            + 24
            + 80
            + 24
            + 24
            + all_dylibs_cmdsize
            + 16;

        let mach_header_size = 32usize;
        let text_fileoff = align_up(mach_header_size + sizeofcmds, 16);
        let text_size = asm.predicted_text_size();
        let rodata_fileoff = align_up(text_fileoff + text_size, 16);
        let rodata_size = asm.rodata.len();

        let text_seg_size = align_up_u64((rodata_fileoff + rodata_size) as u64, PAGE_SIZE);
        let data_const_vmaddr = text_seg_size;
        let data_const_fileoff = text_seg_size;
        let data_const_seg_size = if has_imports { PAGE_SIZE } else { 0 };

        let linkedit_vmaddr = data_const_vmaddr + data_const_seg_size;
        let linkedit_fileoff = data_const_fileoff + data_const_seg_size;

        // __TEXT vmaddr is 0 for MH_DYLIB.
        let text_vmaddr = text_fileoff as u64;
        let rodata_vmaddr = rodata_fileoff as u64;
        let got_vmaddr = data_const_vmaddr;

        // Resolve exported symbols and local symbols before `finalize` consumes `asm`.
        let mut export_entries: Vec<(String, u64)> = Vec::with_capacity(exports.len());
        let mut export_set: BTreeSet<(String, u64)> = BTreeSet::new();
        for (cname, lbl) in exports {
            let rel = asm
                .label_byte_offset(*lbl)
                .ok_or_else(|| MachOError(format!("exported label `{cname}` not bound")))?;
            let macho_name = format!("_{cname}");
            let addr = text_vmaddr + rel as u64;
            export_set.insert((macho_name.clone(), addr));
            export_entries.push((macho_name, addr));
        }
        export_entries.sort_by(|a, b| a.0.cmp(&b.0));

        let mut local_entries: Vec<(String, u64)> = Vec::new();
        for (name, lbl) in &asm.symbols {
            if let Some(rel) = asm.label_byte_offset(*lbl) {
                let addr = text_vmaddr + rel as u64;
                let macho_name = format!("_{name}");
                if !export_set.contains(&(macho_name, addr)) {
                    local_entries.push((format!("l_flint_{name}"), addr));
                }
            }
        }
        local_entries.sort_by_key(|(_, addr)| *addr);

        let imports = asm.imports.clone();
        let rodata = asm.rodata.clone();
        let code_bytes = asm
            .finalize(text_vmaddr, rodata_vmaddr, got_vmaddr)
            .map_err(MachOError)?;
        debug_assert_eq!(code_bytes.len(), text_size);

        // Build `__LINKEDIT` payloads.
        let fixups_blob = if has_imports {
            build_chained_fixups(&imports, data_const_fileoff, true, use_flat_lookup)
        } else {
            Vec::new()
        };
        let exports_blob = build_exports_trie(&export_entries);

        let mut linkedit = Vec::new();
        let fixups_fileoff = linkedit_fileoff as usize + linkedit.len();
        let fixups_size = fixups_blob.len();
        linkedit.extend_from_slice(&fixups_blob);
        pad_to(&mut linkedit, 8);

        let exports_fileoff = linkedit_fileoff as usize + linkedit.len();
        let exports_size = exports_blob.len();
        linkedit.extend_from_slice(&exports_blob);
        pad_to(&mut linkedit, 8);

        // LC_SYMTAB + LC_DYSYMTAB order: [LOCAL ... | EXTDEF ... | UNDEF ...]
        let nlocalsym = local_entries.len() as u32;
        let nextdefsym = export_entries.len() as u32;
        let nundefsym = imports.len() as u32;
        let iextdefsym = nlocalsym;
        let iundefsym = nlocalsym + nextdefsym;
        let nsyms = nlocalsym + nextdefsym + nundefsym;

        let symoff = linkedit_fileoff as usize + linkedit.len();
        let mut strtab: Vec<u8> = vec![0x20, 0x00];
        let mut push_sym = |name: &str, n_type: u8, n_sect: u8, n_desc: u16, n_value: u64| {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            put_u32(&mut linkedit, strx);
            linkedit.push(n_type);
            linkedit.push(n_sect);
            put_u16(&mut linkedit, n_desc);
            put_u64(&mut linkedit, n_value);
        };
        for (name, addr) in &local_entries {
            push_sym(name, 0x0E, 1, 0, *addr); // N_SECT (local)
        }
        for (name, addr) in &export_entries {
            push_sym(name, 0x0F, 1, 0, *addr); // N_SECT | N_EXT (exported)
        }
        let undef_desc: u16 = if use_flat_lookup { 0xFE00 } else { 1u16 << 8 };
        for imp in &imports {
            push_sym(imp, 0x01, 0, undef_desc, 0); // N_UNDF | N_EXT
        }
        pad_to(&mut linkedit, 8);

        let stroff = linkedit_fileoff as usize + linkedit.len();
        while strtab.len() % 8 != 0 {
            strtab.push(0);
        }
        let strsize = strtab.len();
        linkedit.extend_from_slice(&strtab);
        pad_to(&mut linkedit, 16);

        let codesig_fileoff = linkedit_fileoff as usize + linkedit.len();
        let ident = id_name.rsplit('/').next().unwrap_or(id_name);
        let codesig_size = predicted_codesig_size(codesig_fileoff, ident);
        let linkedit_filesize = (linkedit.len() + codesig_size) as u64;
        let linkedit_vmsize = align_up_u64(linkedit_filesize, PAGE_SIZE);

        // Deterministic UUID from code + rodata + export names
        let uuid = {
            let mut h = Sha256::new();
            h.update(&code_bytes);
            h.update(&rodata);
            for (name, _) in &export_entries {
                h.update(name.as_bytes());
            }
            let d = h.finalize();
            let mut u = [0u8; 16];
            u.copy_from_slice(&d[..16]);
            u[6] = (u[6] & 0x0F) | 0x40;
            u[8] = (u[8] & 0x3F) | 0x80;
            u
        };

        let mut img = Vec::with_capacity(codesig_fileoff + codesig_size);

        // 1. Mach-O header (32 bytes)
        put_u32(&mut img, MH_MAGIC_64);
        put_u32(&mut img, CPU_TYPE_ARM64);
        put_u32(&mut img, CPU_SUBTYPE_ARM64_ALL);
        put_u32(&mut img, MH_DYLIB);
        put_u32(&mut img, ncmds);
        put_u32(&mut img, sizeofcmds as u32);
        let mh_flags = if use_flat_lookup {
            MH_DYLDLINK | MH_NO_REEXPORTED_DYLIBS
        } else {
            MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_NO_REEXPORTED_DYLIBS
        };
        put_u32(&mut img, mh_flags);
        put_u32(&mut img, 0);

        // 2. Load commands
        // LC_SEGMENT_64 __TEXT + __text + __const
        put_segment(
            &mut img,
            "__TEXT",
            0,
            text_seg_size,
            0,
            text_seg_size,
            5,
            5,
            2,
            0,
        );
        put_section(
            &mut img,
            "__text",
            "__TEXT",
            text_vmaddr,
            text_size as u64,
            text_fileoff as u32,
            4,
            S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
        );
        put_section(
            &mut img,
            "__const",
            "__TEXT",
            rodata_vmaddr,
            rodata_size as u64,
            rodata_fileoff as u32,
            4,
            0,
        );

        // LC_SEGMENT_64 __DATA_CONST + __got
        if has_imports {
            put_segment(
                &mut img,
                "__DATA_CONST",
                data_const_vmaddr,
                data_const_seg_size,
                data_const_fileoff,
                data_const_seg_size,
                3,
                3,
                1,
                SG_READ_ONLY,
            );
            put_section(
                &mut img,
                "__got",
                "__DATA_CONST",
                got_vmaddr,
                (imports.len() * 8) as u64,
                data_const_fileoff as u32,
                3,
                S_NON_LAZY_SYMBOL_POINTERS,
            );
        }

        // LC_SEGMENT_64 __LINKEDIT
        put_segment(
            &mut img,
            "__LINKEDIT",
            linkedit_vmaddr,
            linkedit_vmsize,
            linkedit_fileoff,
            linkedit_filesize,
            1,
            1,
            0,
            0,
        );

        // LC_ID_DYLIB
        put_u32(&mut img, LC_ID_DYLIB);
        put_u32(&mut img, id_cmdsize as u32);
        put_u32(&mut img, 24);
        put_u32(&mut img, 1); // timestamp
        put_u32(&mut img, 0x0001_0000); // current_version 1.0.0
        put_u32(&mut img, 0x0001_0000); // compat_version 1.0.0
        img.extend_from_slice(&id_bytes);
        pad_to(&mut img, 8);

        // LC_DYLD_CHAINED_FIXUPS
        if has_imports {
            put_u32(&mut img, LC_DYLD_CHAINED_FIXUPS);
            put_u32(&mut img, 16);
            put_u32(&mut img, fixups_fileoff as u32);
            put_u32(&mut img, fixups_size as u32);
        }

        // LC_DYLD_EXPORTS_TRIE
        put_u32(&mut img, LC_DYLD_EXPORTS_TRIE);
        put_u32(&mut img, 16);
        put_u32(&mut img, exports_fileoff as u32);
        put_u32(&mut img, exports_size as u32);

        // LC_SYMTAB
        put_u32(&mut img, LC_SYMTAB);
        put_u32(&mut img, 24);
        put_u32(&mut img, symoff as u32);
        put_u32(&mut img, nsyms);
        put_u32(&mut img, stroff as u32);
        put_u32(&mut img, strsize as u32);

        // LC_DYSYMTAB
        put_u32(&mut img, LC_DYSYMTAB);
        put_u32(&mut img, 80);
        put_u32(&mut img, 0); // ilocalsym
        put_u32(&mut img, nlocalsym);
        put_u32(&mut img, iextdefsym);
        put_u32(&mut img, nextdefsym);
        put_u32(&mut img, iundefsym);
        put_u32(&mut img, nundefsym);
        for _ in 0..12 {
            put_u32(&mut img, 0);
        }

        // LC_UUID
        put_u32(&mut img, LC_UUID);
        put_u32(&mut img, 24);
        img.extend_from_slice(&uuid);

        // LC_BUILD_VERSION (macOS 14.0)
        put_u32(&mut img, LC_BUILD_VERSION);
        put_u32(&mut img, 24);
        put_u32(&mut img, 1); // PLATFORM_MACOS
        put_u32(&mut img, 0x000E_0000);
        put_u32(&mut img, 0x000E_0000);
        put_u32(&mut img, 0);

        // LC_LOAD_DYLIB (/usr/lib/libSystem.B.dylib + extra frameworks/dylibs)
        for (i, (dpath, &dcmdsz)) in dylib_paths.iter().zip(dylib_cmdsizes.iter()).enumerate() {
            put_u32(&mut img, LC_LOAD_DYLIB);
            put_u32(&mut img, dcmdsz as u32);
            put_u32(&mut img, 24);
            put_u32(&mut img, 2);
            put_u32(&mut img, if i == 0 { 0x054C_0000 } else { 0x0001_0000 });
            put_u32(&mut img, 0x0001_0000);
            img.extend_from_slice(dpath);
            pad_to(&mut img, 8);
        }

        // LC_CODE_SIGNATURE
        put_u32(&mut img, LC_CODE_SIGNATURE);
        put_u32(&mut img, 16);
        put_u32(&mut img, codesig_fileoff as u32);
        put_u32(&mut img, codesig_size as u32);

        debug_assert_eq!(img.len(), mach_header_size + sizeofcmds);

        // 3. __TEXT section contents
        pad_to_abs(&mut img, text_fileoff);
        img.extend_from_slice(&code_bytes);
        pad_to_abs(&mut img, rodata_fileoff);
        img.extend_from_slice(&rodata);
        pad_to_abs(&mut img, text_seg_size as usize);

        // 4. __DATA_CONST (__got with DYLD_CHAINED_PTR_64_OFFSET bind entries)
        if has_imports {
            debug_assert_eq!(img.len(), data_const_fileoff as usize);
            for (i, _) in imports.iter().enumerate() {
                let next: u64 = if i + 1 < imports.len() { 2 } else { 0 }; // 2 * 4 = 8 bytes
                let bind_word: u64 = (1u64 << 63) | (next << 51) | (i as u64);
                put_u64(&mut img, bind_word);
            }
            pad_to_abs(&mut img, linkedit_fileoff as usize);
        }

        // 5. __LINKEDIT payloads before code signature
        debug_assert_eq!(img.len(), linkedit_fileoff as usize);
        img.extend_from_slice(&linkedit);
        debug_assert_eq!(img.len(), codesig_fileoff);

        // 6. Ad-hoc SHA-256 CodeDirectory signature (execSegFlags = 0 for dylib!)
        let codesig = build_adhoc_codesig(&img, ident, text_seg_size, 0);
        debug_assert_eq!(codesig.len(), codesig_size);
        img.extend_from_slice(&codesig);

        Ok(img)
    }

    /// Emit a relocatable macOS ARM64 Mach-O object file (`MH_OBJECT`, `.o`) compatible with
    /// Apple `ld64`, `clang`, and `rustc`.
    ///
    /// - `exports` lists `(c_export_name, label)` pairs emitted as external global symbols (`_<name>`).
    /// - All other functions and runtime helpers are emitted as non-external local symbols so
    ///   multiple Flint static libraries link into the same host binary with zero symbol collisions.
    pub fn build_object(mut asm: Asm, exports: &[(String, Label)]) -> Result<Vec<u8>, MachOError> {
        let imports = asm.imports.clone();
        let rodata = asm.rodata.clone();
        let has_rodata = !rodata.is_empty();

        // Resolve symbol offsets before `finalize_object` consumes fixups.
        let mut export_entries: Vec<(String, u64)> = Vec::with_capacity(exports.len());
        let mut export_offsets: BTreeSet<(String, u64)> = BTreeSet::new();
        for (cname, lbl) in exports {
            let rel = asm
                .label_byte_offset(*lbl)
                .ok_or_else(|| MachOError(format!("exported label `{cname}` not bound")))?;
            let macho_name = format!("_{cname}");
            export_offsets.insert((macho_name.clone(), rel as u64));
            export_entries.push((macho_name, rel as u64));
        }
        export_entries.sort_by(|a, b| a.0.cmp(&b.0));

        let mut local_entries: Vec<(String, u8, u64)> = Vec::new();
        for (name, lbl) in &asm.symbols {
            if let Some(rel) = asm.label_byte_offset(*lbl) {
                let macho_name = format!("_{name}");
                if !export_offsets.contains(&(macho_name.clone(), rel as u64)) {
                    // Prefix internal local symbols with `l_` so Apple `ld64` treats them as
                    // translation-unit-private symbols that never collide across `.a` archives.
                    local_entries.push((format!("l_flint_{name}"), 1, rel as u64));
                }
            }
        }

        let (code_bytes, obj_relocs) = asm.finalize_object().map_err(MachOError)?;
        let text_size = code_bytes.len();
        let rodata_vmaddr = align_up(text_size, 16) as u64;

        // Collect synthetic local symbols needed by rodata/label relocations (avoids ARM64_RELOC_ADDEND).
        let mut rodata_sym_map: BTreeMap<usize, u32> = BTreeMap::new();
        let mut label_sym_map: BTreeMap<usize, u32> = BTreeMap::new();
        for r in &obj_relocs {
            match r.kind {
                Arm64ObjRelocKind::Page21Rodata { rodata_off }
                | Arm64ObjRelocKind::PageOff12Rodata { rodata_off } => {
                    rodata_sym_map.entry(rodata_off).or_insert_with(|| {
                        let idx = local_entries.len() as u32;
                        local_entries.push((
                            format!("l_flint_ro_{rodata_off}"),
                            2,
                            rodata_vmaddr + rodata_off as u64,
                        ));
                        idx
                    });
                }
                Arm64ObjRelocKind::Page21Label { label_byte_off }
                | Arm64ObjRelocKind::PageOff12Label { label_byte_off } => {
                    label_sym_map.entry(label_byte_off).or_insert_with(|| {
                        let idx = local_entries.len() as u32;
                        local_entries.push((
                            format!("l_flint_lbl_{label_byte_off}"),
                            1,
                            label_byte_off as u64,
                        ));
                        idx
                    });
                }
                _ => {}
            }
        }

        // Strict LC_DYSYMTAB symbol order: [LOCAL ... | EXTDEF ... | UNDEF ...]
        let nlocalsym = local_entries.len() as u32;
        let nextdefsym = export_entries.len() as u32;
        let nundefsym = imports.len() as u32;
        let iextdefsym = nlocalsym;
        let iundefsym = nlocalsym + nextdefsym;
        let nsyms = nlocalsym + nextdefsym + nundefsym;

        // Build Mach-O relocation_info array (8 bytes each)
        // ARM64 relocation types: BRANCH26=2, PAGE21=3, PAGEOFF12=4, GOT_LOAD_PAGE21=5, GOT_LOAD_PAGEOFF12=6
        let mut reloc_bytes = Vec::with_capacity(obj_relocs.len() * 8);
        for r in &obj_relocs {
            let (sym_idx, pcrel, r_type): (u32, u32, u32) = match r.kind {
                Arm64ObjRelocKind::Branch26 { import_idx } => (iundefsym + import_idx as u32, 1, 2),
                Arm64ObjRelocKind::Page21Rodata { rodata_off } => (rodata_sym_map[&rodata_off], 1, 3),
                Arm64ObjRelocKind::PageOff12Rodata { rodata_off } => (rodata_sym_map[&rodata_off], 0, 4),
                Arm64ObjRelocKind::Page21Label { label_byte_off } => (label_sym_map[&label_byte_off], 1, 3),
                Arm64ObjRelocKind::PageOff12Label { label_byte_off } => (label_sym_map[&label_byte_off], 0, 4),
                Arm64ObjRelocKind::GotLoadPage21 { import_idx } => (iundefsym + import_idx as u32, 1, 5),
                Arm64ObjRelocKind::GotLoadPageOff12 { import_idx } => (iundefsym + import_idx as u32, 0, 6),
            };
            let r_info: u32 =
                (sym_idx & 0x00FF_FFFF) | (pcrel << 24) | (2u32 << 25) | (1u32 << 27) | (r_type << 28);
            put_u32(&mut reloc_bytes, r.byte_off);
            put_u32(&mut reloc_bytes, r_info);
        }

        // Build nlist_64 table and string table
        let mut symtab_bytes = Vec::with_capacity((nsyms as usize) * 16);
        let mut strtab: Vec<u8> = vec![0x00];
        let mut push_sym = |name: &str, n_type: u8, n_sect: u8, n_value: u64| {
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            put_u32(&mut symtab_bytes, strx);
            symtab_bytes.push(n_type);
            symtab_bytes.push(n_sect);
            put_u16(&mut symtab_bytes, 0);
            put_u64(&mut symtab_bytes, n_value);
        };
        for (name, sect, addr) in &local_entries {
            push_sym(name, 0x0E, *sect, *addr); // N_SECT (local)
        }
        for (name, addr) in &export_entries {
            push_sym(name, 0x0F, 1, *addr); // N_SECT | N_EXT (global defined)
        }
        for imp in &imports {
            push_sym(imp, 0x01, 0, 0); // N_UNDF | N_EXT (undefined external)
        }
        while strtab.len() % 8 != 0 {
            strtab.push(0);
        }

        // Load commands (4 total):
        // 0: LC_SEGMENT_64 ("" with 1 or 2 sections)
        // 1: LC_BUILD_VERSION (24)
        // 2: LC_SYMTAB (24)
        // 3: LC_DYSYMTAB (80)
        let nsects: u32 = if has_rodata { 2 } else { 1 };
        let seg_cmdsize = 72 + (nsects as usize) * 80;
        let sizeofcmds = seg_cmdsize + 24 + 24 + 80;
        let header_size = 32usize;

        let text_fileoff = align_up(header_size + sizeofcmds, 16);
        let rodata_fileoff = align_up(text_fileoff + text_size, 16);
        let seg_filesize = if has_rodata {
            (rodata_fileoff - text_fileoff) + rodata.len()
        } else {
            text_size
        };
        let reloff = align_up(text_fileoff + seg_filesize, 8);
        let symoff = align_up(reloff + reloc_bytes.len(), 8);
        let stroff = symoff + symtab_bytes.len();
        let total_size = stroff + strtab.len();

        let mut img = Vec::with_capacity(total_size);
        // Mach-O header
        put_u32(&mut img, MH_MAGIC_64);
        put_u32(&mut img, CPU_TYPE_ARM64);
        put_u32(&mut img, CPU_SUBTYPE_ARM64_ALL);
        put_u32(&mut img, MH_OBJECT);
        put_u32(&mut img, 4); // ncmds
        put_u32(&mut img, sizeofcmds as u32);
        put_u32(&mut img, 0); // flags (contiguous __text)
        put_u32(&mut img, 0);

        // LC_SEGMENT_64 (unnamed segment covering __text + optional __const)
        put_segment(
            &mut img,
            "",
            0,
            seg_filesize as u64,
            text_fileoff as u64,
            seg_filesize as u64,
            7,
            7,
            nsects,
            0,
        );
        put_section_with_relocs(
            &mut img,
            "__text",
            "__TEXT",
            0,
            text_size as u64,
            text_fileoff as u32,
            4,
            if obj_relocs.is_empty() { 0 } else { reloff as u32 },
            obj_relocs.len() as u32,
            S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
        );
        if has_rodata {
            put_section_with_relocs(
                &mut img,
                "__const",
                "__TEXT",
                rodata_vmaddr,
                rodata.len() as u64,
                rodata_fileoff as u32,
                4,
                0,
                0,
                0,
            );
        }

        // LC_BUILD_VERSION (macOS 14.0)
        put_u32(&mut img, LC_BUILD_VERSION);
        put_u32(&mut img, 24);
        put_u32(&mut img, 1); // PLATFORM_MACOS
        put_u32(&mut img, 0x000E_0000);
        put_u32(&mut img, 0x000E_0000);
        put_u32(&mut img, 0);

        // LC_SYMTAB
        put_u32(&mut img, LC_SYMTAB);
        put_u32(&mut img, 24);
        put_u32(&mut img, symoff as u32);
        put_u32(&mut img, nsyms);
        put_u32(&mut img, stroff as u32);
        put_u32(&mut img, strtab.len() as u32);

        // LC_DYSYMTAB
        put_u32(&mut img, LC_DYSYMTAB);
        put_u32(&mut img, 80);
        put_u32(&mut img, 0); // ilocalsym
        put_u32(&mut img, nlocalsym);
        put_u32(&mut img, iextdefsym);
        put_u32(&mut img, nextdefsym);
        put_u32(&mut img, iundefsym);
        put_u32(&mut img, nundefsym);
        for _ in 0..12 {
            put_u32(&mut img, 0);
        }

        debug_assert_eq!(img.len(), header_size + sizeofcmds);
        pad_to_abs(&mut img, text_fileoff);
        img.extend_from_slice(&code_bytes);
        if has_rodata {
            pad_to_abs(&mut img, rodata_fileoff);
            img.extend_from_slice(&rodata);
        }
        pad_to_abs(&mut img, reloff);
        img.extend_from_slice(&reloc_bytes);
        pad_to_abs(&mut img, symoff);
        img.extend_from_slice(&symtab_bytes);
        debug_assert_eq!(img.len(), stroff);
        img.extend_from_slice(&strtab);
        debug_assert_eq!(img.len(), total_size);

        Ok(img)
    }
}

fn build_chained_fixups(
    imports: &[String],
    data_const_fileoff: u64,
    is_dylib: bool,
    flat_lookup: bool,
) -> Vec<u8> {
    // Executable segments: 0=__PAGEZERO, 1=__TEXT, 2=__DATA_CONST, 3=__LINKEDIT (seg_count=4).
    // Dylib segments:      0=__TEXT, 1=__DATA_CONST, 2=__LINKEDIT (seg_count=3).
    let header_size = 28u32; // dyld_chained_fixups_header
    let starts_off = align_up(header_size as usize, 8) as u32; // 32

    let seg_count: u32 = if is_dylib { 3 } else { 4 };
    // dyld_chained_starts_in_image: seg_count(4) + seg_count * seg_info_offset(4)
    let seg_info_rel = align_up(4 + (seg_count as usize) * 4, 4) as u32;
    // dyld_chained_starts_in_segment: size(4) + page_size(2) + pointer_format(2) +
    //   segment_offset(8) + max_valid_pointer(4) + page_count(2) + page_start[1](2) = 24 bytes
    let seg_info_size = 24u32;
    let starts_total = seg_info_rel + seg_info_size;

    let imports_off = align_up((starts_off + starts_total) as usize, 4) as u32;
    let imports_size = (imports.len() as u32) * 4;
    let symbols_off = imports_off + imports_size;

    // Build symbol string pool (first byte is 0 so offset 0 is empty string)
    let mut sym_pool = vec![0u8];
    let mut name_offsets = Vec::with_capacity(imports.len());
    for sym in imports {
        name_offsets.push(sym_pool.len() as u32);
        sym_pool.extend_from_slice(sym.as_bytes());
        sym_pool.push(0);
    }

    let mut buf = Vec::new();
    // dyld_chained_fixups_header
    put_u32(&mut buf, 0); // fixups_version
    put_u32(&mut buf, starts_off);
    put_u32(&mut buf, imports_off);
    put_u32(&mut buf, symbols_off);
    put_u32(&mut buf, imports.len() as u32);
    put_u32(&mut buf, DYLD_CHAINED_IMPORT);
    put_u32(&mut buf, 0); // symbols_format = uncompressed
    pad_to(&mut buf, 8);
    debug_assert_eq!(buf.len(), starts_off as usize);

    // dyld_chained_starts_in_image
    put_u32(&mut buf, seg_count);
    if is_dylib {
        put_u32(&mut buf, 0); // __TEXT
        put_u32(&mut buf, seg_info_rel); // __DATA_CONST
        put_u32(&mut buf, 0); // __LINKEDIT
    } else {
        put_u32(&mut buf, 0); // __PAGEZERO
        put_u32(&mut buf, 0); // __TEXT
        put_u32(&mut buf, seg_info_rel); // __DATA_CONST
        put_u32(&mut buf, 0); // __LINKEDIT
    }

    // dyld_chained_starts_in_segment for __DATA_CONST
    put_u32(&mut buf, seg_info_size);
    put_u16(&mut buf, PAGE_SIZE as u16);
    put_u16(
        &mut buf,
        if is_dylib {
            DYLD_CHAINED_PTR_64_OFFSET
        } else {
            DYLD_CHAINED_PTR_64
        },
    );
    put_u64(&mut buf, data_const_fileoff);
    put_u32(&mut buf, 0); // max_valid_pointer
    put_u16(&mut buf, 1); // page_count
    put_u16(&mut buf, 0); // page_start[0] = byte offset 0 in __DATA_CONST (not NONE)
    let _ = DYLD_CHAINED_PTR_START_NONE;

    debug_assert_eq!(buf.len(), imports_off as usize);

    // dyld_chained_import array
    // lib_ordinal = 1 (libSystem.B.dylib) in two-level mode, or 0xFE (BIND_SPECIAL_DYLIB_FLAT_LOOKUP = -2)
    // when additional frameworks/dylibs are linked via `@link(...)`.
    let lib_ordinal: u32 = if flat_lookup { 0xFE } else { 1 };
    for name_off in name_offsets {
        let entry: u32 = lib_ordinal | (name_off << 9);
        put_u32(&mut buf, entry);
    }
    debug_assert_eq!(buf.len(), symbols_off as usize);
    buf.extend_from_slice(&sym_pool);
    buf
}

fn push_uleb128(buf: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn uleb128_len(mut val: u64) -> usize {
    let mut n = 1;
    while val >= 0x80 {
        val >>= 7;
        n += 1;
    }
    n
}

#[derive(Default)]
struct ByteTrieNode {
    export_addr: Option<u64>,
    children: BTreeMap<u8, ByteTrieNode>,
}

struct RadixTrieNode {
    export_addr: Option<u64>,
    edges: Vec<(Vec<u8>, usize)>,
}

fn compress_trie(node: &ByteTrieNode, out: &mut Vec<RadixTrieNode>) -> usize {
    let idx = out.len();
    out.push(RadixTrieNode {
        export_addr: node.export_addr,
        edges: Vec::new(),
    });
    let mut edges = Vec::with_capacity(node.children.len());
    for (&b, child) in &node.children {
        let mut label = vec![b];
        let mut cur = child;
        while cur.export_addr.is_none() && cur.children.len() == 1 {
            let (&nb, next_child) = cur.children.iter().next().unwrap();
            label.push(nb);
            cur = next_child;
        }
        let child_idx = compress_trie(cur, out);
        edges.push((label, child_idx));
    }
    out[idx].edges = edges;
    idx
}

/// Build a spec-compliant Mach-O `LC_DYLD_EXPORTS_TRIE` for `dlsym` symbol lookup.
fn build_exports_trie(exports: &[(String, u64)]) -> Vec<u8> {
    if exports.is_empty() {
        return vec![0u8; 8];
    }
    let mut root = ByteTrieNode::default();
    for (name, addr) in exports {
        let mut cur = &mut root;
        for &b in name.as_bytes() {
            cur = cur.children.entry(b).or_default();
        }
        cur.export_addr = Some(*addr);
    }

    let mut nodes: Vec<RadixTrieNode> = Vec::new();
    compress_trie(&root, &mut nodes);

    // Precompute terminal info bytes for each node
    let term_blobs: Vec<Vec<u8>> = nodes
        .iter()
        .map(|n| {
            let mut tb = Vec::new();
            if let Some(addr) = n.export_addr {
                push_uleb128(&mut tb, 0); // EXPORT_SYMBOL_FLAGS_KIND_REGULAR
                push_uleb128(&mut tb, addr);
            }
            tb
        })
        .collect();

    // Iteratively relax ULEB128 child offsets until exact convergence
    let mut offsets = vec![0usize; nodes.len()];
    loop {
        let mut changed = false;
        let mut cur = 0usize;
        for (i, node) in nodes.iter().enumerate() {
            if offsets[i] != cur {
                offsets[i] = cur;
                changed = true;
            }
            let tb = &term_blobs[i];
            cur += uleb128_len(tb.len() as u64) + tb.len() + 1; // terminal_size + blob + child_count
            for (label, child_idx) in &node.edges {
                cur += label.len() + 1 + uleb128_len(offsets[*child_idx] as u64);
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        debug_assert_eq!(out.len(), offsets[i]);
        let tb = &term_blobs[i];
        push_uleb128(&mut out, tb.len() as u64);
        out.extend_from_slice(tb);
        out.push(node.edges.len() as u8);
        for (label, child_idx) in &node.edges {
            out.extend_from_slice(label);
            out.push(0);
            push_uleb128(&mut out, offsets[*child_idx] as u64);
        }
    }
    pad_to(&mut out, 8);
    out
}

fn predicted_codesig_size(code_limit: usize, ident: &str) -> usize {
    let n_code_slots = code_limit.div_ceil(CS_PAGE_SIZE);
    let cd_header_size = 88usize; // CS_CodeDirectory v0x20400 (with execSeg fields)
    let ident_len = ident.len() + 1;
    let cd_size = cd_header_size + ident_len + n_code_slots * 32;
    // SuperBlob header (12) + 1 BlobIndex (8) + CodeDirectory
    align_up(12 + 8 + cd_size, 16)
}

fn build_adhoc_codesig(
    img_before_sig: &[u8],
    ident: &str,
    exec_seg_limit: u64,
    exec_seg_flags: u64,
) -> Vec<u8> {
    let code_limit = img_before_sig.len();
    let n_code_slots = code_limit.div_ceil(CS_PAGE_SIZE);
    let cd_header_size = 88u32;
    let ident_bytes = ident.as_bytes();
    let ident_off = cd_header_size;
    let hash_off = ident_off + (ident_bytes.len() as u32) + 1;
    let cd_size = hash_off + (n_code_slots as u32) * 32;

    let sb_header_size = 12u32 + 8u32; // SuperBlob + 1 BlobIndex
    let total_size = align_up((sb_header_size + cd_size) as usize, 16);

    let mut out = Vec::with_capacity(total_size);
    // CS_SuperBlob (big-endian!)
    put_be32(&mut out, CSMAGIC_EMBEDDED_SIGNATURE);
    put_be32(&mut out, total_size as u32);
    put_be32(&mut out, 1); // count = 1
    // CS_BlobIndex
    put_be32(&mut out, CSSLOT_CODEDIRECTORY);
    put_be32(&mut out, sb_header_size);

    // CS_CodeDirectory v0x20400 (88 bytes)
    put_be32(&mut out, CSMAGIC_CODEDIRECTORY);
    put_be32(&mut out, cd_size);
    put_be32(&mut out, 0x0002_0400); // version
    put_be32(&mut out, CS_ADHOC | CS_LINKER_SIGNED); // flags
    put_be32(&mut out, hash_off);
    put_be32(&mut out, ident_off);
    put_be32(&mut out, 0); // nSpecialSlots
    put_be32(&mut out, n_code_slots as u32);
    put_be32(&mut out, code_limit as u32);
    out.push(32); // hashSize = 32 (SHA-256)
    out.push(2); // hashType = CS_HASHTYPE_SHA256
    out.push(0); // platform
    out.push(12); // pageSize = log2(4096) = 12
    put_be32(&mut out, 0); // spare2
    // v0x20100: scatterOffset
    put_be32(&mut out, 0);
    // v0x20200: teamOffset
    put_be32(&mut out, 0);
    // v0x20300: spare3 + codeLimit64
    put_be32(&mut out, 0);
    put_be64(&mut out, 0);
    // v0x20400: execSegBase, execSegLimit, execSegFlags
    put_be64(&mut out, 0);
    put_be64(&mut out, exec_seg_limit);
    put_be64(&mut out, exec_seg_flags);

    // Identifier string (null-terminated)
    out.extend_from_slice(ident_bytes);
    out.push(0);

    // SHA-256 hash of every 4 KiB page in `img_before_sig`
    if n_code_slots >= 64 {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8)
            .min(n_code_slots);
        let chunk_pages = n_code_slots.div_ceil(threads);
        let mut hashes = vec![0u8; n_code_slots * 32];
        std::thread::scope(|s| {
            for (ci, hchunk) in hashes.chunks_mut(chunk_pages * 32).enumerate() {
                let start_page = ci * chunk_pages;
                s.spawn(move || {
                    let count = hchunk.len() / 32;
                    for i in 0..count {
                        let off = (start_page + i) * CS_PAGE_SIZE;
                        let end = (off + CS_PAGE_SIZE).min(code_limit);
                        let digest = Sha256::digest(&img_before_sig[off..end]);
                        hchunk[i * 32..(i + 1) * 32].copy_from_slice(&digest);
                    }
                });
            }
        });
        out.extend_from_slice(&hashes);
    } else {
        let mut off = 0usize;
        while off < code_limit {
            let end = (off + CS_PAGE_SIZE).min(code_limit);
            let digest = Sha256::digest(&img_before_sig[off..end]);
            out.extend_from_slice(&digest);
            off = end;
        }
    }

    pad_to(&mut out, 16);
    out
}

#[allow(clippy::too_many_arguments)]
fn put_segment(
    buf: &mut Vec<u8>,
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    nsects: u32,
    flags: u32,
) {
    put_u32(buf, LC_SEGMENT_64);
    put_u32(buf, 72 + nsects * 80);
    put_fixed_str16(buf, name);
    put_u64(buf, vmaddr);
    put_u64(buf, vmsize);
    put_u64(buf, fileoff);
    put_u64(buf, filesize);
    put_u32(buf, maxprot);
    put_u32(buf, initprot);
    put_u32(buf, nsects);
    put_u32(buf, flags);
}

#[allow(clippy::too_many_arguments)]
fn put_section(
    buf: &mut Vec<u8>,
    sectname: &str,
    segname: &str,
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    flags: u32,
) {
    put_section_with_relocs(buf, sectname, segname, addr, size, offset, align, 0, 0, flags);
}

#[allow(clippy::too_many_arguments)]
fn put_section_with_relocs(
    buf: &mut Vec<u8>,
    sectname: &str,
    segname: &str,
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    reloff: u32,
    nreloc: u32,
    flags: u32,
) {
    put_fixed_str16(buf, sectname);
    put_fixed_str16(buf, segname);
    put_u64(buf, addr);
    put_u64(buf, size);
    put_u32(buf, offset);
    put_u32(buf, align);
    put_u32(buf, reloff);
    put_u32(buf, nreloc);
    put_u32(buf, flags);
    put_u32(buf, 0); // reserved1
    put_u32(buf, 0); // reserved2
    put_u32(buf, 0); // reserved3
}

fn put_fixed_str16(buf: &mut Vec<u8>, s: &str) {
    let mut b = [0u8; 16];
    let n = s.len().min(16);
    b[..n].copy_from_slice(&s.as_bytes()[..n]);
    buf.extend_from_slice(&b);
}

fn put_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_be32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_be_bytes());
}

fn put_be64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_be_bytes());
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn align_up_u64(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    while buf.len() % align != 0 {
        buf.push(0);
    }
}

fn pad_to_abs(buf: &mut Vec<u8>, target_len: usize) {
    debug_assert!(buf.len() <= target_len);
    buf.resize(target_len, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::Cond;
    use std::os::unix::fs::PermissionsExt;
    use std::process::Command;

    #[test]
    fn emit_and_execute_self_signed_arm64_neon_macho() {
        let mut a = Asm::new();
        let data_off = a.add_rodata(b"ab\ncd\nef\ngh\nij\n\n"); // 16 bytes, 6 newlines
        let msg_off = a.add_rodata(b"OK6\n");

        let main = a.new_label("main");
        let fail = a.new_label("fail");
        a.bind(main);
        a.stp_pre(29, 30, 31, -16);
        a.mov_sp(29, 31);

        // Test NEON count of '\n' (10) in 16-byte buffer
        a.load_rodata_addr(0, data_off);
        a.ldr_q_imm(0, 0, 0);
        a.mov_imm64(1, b'\n' as u64);
        a.dup_16b_gpr(1, 1);
        a.cmeq_16b(0, 0, 1);
        a.ushr_16b_7(0, 0);
        a.uaddlv_16b(0, 0);
        a.umov_h0(2, 0); // x2 should be 6!

        a.cmp_imm(2, 6);
        a.b_cond(Cond::Ne, fail);

        // write(1, "OK6\n", 4)
        a.mov_imm64(0, 1);
        a.load_rodata_addr(1, msg_off);
        a.mov_imm64(2, 4);
        a.bl_import("_write");

        a.mov_imm64(0, 0);
        a.ldp_post(29, 30, 31, 16);
        a.ret();

        a.bind(fail);
        a.mov_imm64(0, 42);
        a.ldp_post(29, 30, 31, 16);
        a.ret();

        let bin = MachOBuilder::build(a, main, "flint_test").expect("build mach-o");
        let path = std::env::temp_dir().join("flint_macho_self_test");
        std::fs::write(&path, &bin).expect("write binary");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();

        let out = Command::new(&path).output().expect("execute self-signed mach-o");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "binary failed with status {:?}, stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.stdout, b"OK6\n");
    }

    #[test]
    fn emit_and_dlopen_self_signed_arm64_dylib() {
        let mut a = Asm::new();
        let add_lbl = a.new_label("add_u64");
        let alloc_fill_lbl = a.new_label("alloc_fill");
        a.add_symbol("add_u64", add_lbl);
        a.add_symbol("alloc_fill", alloc_fill_lbl);

        // u64 add_u64(u64 x, u64 y) { return x + y; }
        a.bind(add_lbl);
        a.add_reg(0, 0, 1);
        a.ret();

        // u64 alloc_fill(u64 val) { p = malloc(16); *p = val; r = *p + 7; free(p); return r; }
        a.bind(alloc_fill_lbl);
        a.stp_pre(29, 30, 31, -32);
        a.mov_sp(29, 31);
        a.stp_off(19, 20, 31, 16);
        a.mov_reg(19, 0); // val
        a.mov_imm64(0, 16);
        a.bl_import("_malloc");
        a.mov_reg(20, 0); // p
        a.str_u64(19, 20, 0);
        a.ldr_u64(19, 20, 0);
        a.add_imm(19, 19, 7);
        a.mov_reg(0, 20);
        a.bl_import("_free");
        a.mov_reg(0, 19);
        a.ldp_off(19, 20, 31, 16);
        a.ldp_post(29, 30, 31, 32);
        a.ret();

        let exports = vec![
            ("add_u64".to_string(), add_lbl),
            ("alloc_fill".to_string(), alloc_fill_lbl),
        ];
        let dylib = MachOBuilder::build_dylib(a, &exports, "@rpath/_flint_self_test.dylib")
            .expect("build dylib");
        let path = std::env::temp_dir().join("flint_macho_self_test.dylib");
        std::fs::write(&path, &dylib).expect("write dylib");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();

        let py = format!(
            "import ctypes; lib = ctypes.CDLL({:?}); \
             lib.add_u64.argtypes = [ctypes.c_uint64, ctypes.c_uint64]; \
             lib.add_u64.restype = ctypes.c_uint64; \
             lib.alloc_fill.argtypes = [ctypes.c_uint64]; \
             lib.alloc_fill.restype = ctypes.c_uint64; \
             assert lib.add_u64(19, 23) == 42; \
             assert lib.alloc_fill(100) == 107; \
             print('DYLIB_OK')",
            path.to_str().unwrap()
        );
        let out = Command::new("python3").args(["-c", &py]).output().expect("python3");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "python3 ctypes.CDLL failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "DYLIB_OK");
    }
}
