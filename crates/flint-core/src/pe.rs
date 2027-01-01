//! Windows PE32+ executables: sections, imports by DLL, unwind tables, and ASLR.
//!
//! Layout:
//!
//! - `.text`: the code.
//! - `.rdata`: constants, the import directory with its import address table (the "GOT" of the
//!   code generators), and the unwind descriptions.
//! - `.pdata`: one `RUNTIME_FUNCTION` for each function, so that exceptions, debuggers and
//!   profilers can walk the stack.
//! - `.reloc`: one empty block. The code reaches everything relative to `rip`, so the loader can
//!   put the image anywhere, but it does so only if there is a relocation directory.

use crate::elf::{align_up, pad_abs, put_u16, put_u32, put_u64};
use std::collections::BTreeMap;

const IMAGE_BASE: u64 = 0x1_4000_0000;
const SECTION_ALIGN: u64 = 0x1000;
const FILE_ALIGN: u64 = 0x200;
const PE_OFF: usize = 0x80;
const SECTIONS: usize = 4;

const SCN_CODE: u32 = 0x6000_0020; // CNT_CODE | MEM_EXECUTE | MEM_READ
const SCN_RDATA: u32 = 0x4000_0040; // CNT_INITIALIZED_DATA | MEM_READ
const SCN_RELOC: u32 = 0x4200_0040; // ... | MEM_DISCARDABLE

/// `HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT | TERMINAL_SERVER_AWARE`
const DLL_CHARACTERISTICS: u16 = 0x8160;

/// The main thread gets as much stack as a worker thread.
pub const STACK_RESERVE: u64 = 16 * 1024 * 1024;

/// Which kind of program Windows starts: with a console, or a windowed one without.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Subsystem {
    #[default]
    Console,
    Gui,
}

/// One step of a function's prologue, as the unwinder has to undo it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnwindOp {
    /// `push reg`
    Push(u8),
    /// `sub rsp, bytes`
    Alloc(u32),
    /// `movups [rsp + offset], xmm` (after the last `Alloc`)
    SaveXmm(u8, u32),
}

/// The prologue of the function in `begin..end` of the code: each step with the offset, from
/// `begin`, of the instruction after it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unwind {
    pub begin: usize,
    pub end: usize,
    pub ops: Vec<(u8, UnwindOp)>,
}

pub struct PeExe<'a> {
    /// `(dll, symbol)` of each import, in the order of the code generator's slots.
    pub imports: &'a [(String, String)],
    pub text_len: usize,
    pub rodata_len: usize,
    /// Offset of the first instruction in the code.
    pub entry: u64,
    /// In the order of the code.
    pub unwind: &'a [Unwind],
    pub subsystem: Subsystem,
}

/// `UNWIND_INFO` of one prologue.
fn unwind_info(ops: &[(u8, UnwindOp)]) -> Result<Vec<u8>, String> {
    let mut codes: Vec<u16> = Vec::new();
    for &(at, op) in ops.iter().rev() {
        let code = |op: u16, info: u16| at as u16 | (op << 8) | (info << 12);
        match op {
            UnwindOp::Push(r) => codes.push(code(0, r as u16)),
            UnwindOp::Alloc(n) if n == 0 || n % 8 != 0 => {
                return Err(format!("cannot describe a stack frame of {n} bytes"));
            }
            UnwindOp::Alloc(n) if n <= 128 => codes.push(code(2, (n / 8 - 1) as u16)),
            UnwindOp::Alloc(n) if n / 8 <= 0xFFFF => codes.extend([code(1, 0), (n / 8) as u16]),
            UnwindOp::Alloc(n) => codes.extend([code(1, 1), n as u16, (n >> 16) as u16]),
            UnwindOp::SaveXmm(x, off) if off % 16 == 0 && off / 16 <= 0xFFFF => {
                codes.extend([code(8, x as u16), (off / 16) as u16])
            }
            UnwindOp::SaveXmm(x, off) => {
                codes.extend([code(9, x as u16), off as u16, (off >> 16) as u16])
            }
        }
    }
    let count = u8::try_from(codes.len()).map_err(|_| "too many unwind codes".to_string())?;
    let prologue = ops.last().map_or(0, |&(at, _)| at);
    let mut out = vec![1, prologue, count, 0];
    for c in &codes {
        put_u16(&mut out, *c);
    }
    if codes.len() % 2 == 1 {
        put_u16(&mut out, 0);
    }
    Ok(out)
}

/// The import directory, laid out at `rva`.
struct Imports {
    bytes: Vec<u8>,
    directory: (u64, u64),
    iat: (u64, u64),
    /// Address of the IAT entry of each import.
    slots: Vec<u64>,
}

fn import_tables(imports: &[(String, String)], rva: u64) -> Imports {
    let mut dlls: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, (dll, _)) in imports.iter().enumerate() {
        dlls.entry(dll).or_default().push(i);
    }
    // The IAT, the lookup tables (the same content), the directory, then the names.
    let table_len: u64 = dlls.values().map(|v| (v.len() as u64 + 1) * 8).sum();
    let dir_len = (dlls.len() as u64 + 1) * 20;
    let names_rva = rva + 2 * table_len + dir_len;
    let mut names: Vec<u8> = Vec::new();
    let mut slots = vec![0u64; imports.len()];
    let mut table: Vec<u8> = Vec::new();
    let mut directory: Vec<u8> = Vec::new();
    for (dll, syms) in &dlls {
        let at = table.len() as u64;
        for &i in syms {
            slots[i] = rva + table.len() as u64;
            put_u64(&mut table, names_rva + names.len() as u64);
            put_u16(&mut names, 0); // hint
            names.extend_from_slice(imports[i].1.as_bytes());
            names.push(0);
            if names.len() % 2 == 1 {
                names.push(0);
            }
        }
        put_u64(&mut table, 0);
        put_u32(&mut directory, (rva + table_len + at) as u32);
        put_u32(&mut directory, 0); // not bound
        put_u32(&mut directory, 0);
        put_u32(&mut directory, (names_rva + names.len() as u64) as u32);
        put_u32(&mut directory, (rva + at) as u32);
        names.extend_from_slice(dll.as_bytes());
        names.push(0);
        if names.len() % 2 == 1 {
            names.push(0);
        }
    }
    directory.extend_from_slice(&[0u8; 20]);
    let mut bytes = table.clone();
    bytes.extend_from_slice(&table);
    bytes.extend_from_slice(&directory);
    bytes.extend_from_slice(&names);
    Imports { bytes, directory: (rva + 2 * table_len, dir_len), iat: (rva, table_len), slots }
}

struct Section {
    name: &'static [u8; 8],
    rva: u64,
    flags: u32,
    bytes: Vec<u8>,
}

/// Build the file. `encode(text_rva, rodata_rva, slots)` gives the final code and constants, where
/// `slots[i]` is the address of the pointer to import `i`.
pub fn build_exe(
    exe: PeExe<'_>,
    encode: impl FnOnce(u64, u64, &[u64]) -> Result<(Vec<u8>, Vec<u8>), String>,
) -> Result<Vec<u8>, String> {
    let text_rva = SECTION_ALIGN;
    let rdata_rva = align_up(text_rva + exe.text_len.max(1) as u64, SECTION_ALIGN);
    let imports = import_tables(exe.imports, align_up(rdata_rva + exe.rodata_len as u64, 16));
    let (text, mut rdata) = encode(text_rva, rdata_rva, &imports.slots)?;
    if text.len() != exe.text_len || rdata.len() != exe.rodata_len {
        return Err("internal error: the code changed its size in the last pass".to_string());
    }
    pad_abs(&mut rdata, (imports.iat.0 - rdata_rva) as usize);
    rdata.extend_from_slice(&imports.bytes);

    let mut pdata: Vec<u8> = Vec::new();
    let mut known: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
    for u in exe.unwind {
        let info = unwind_info(&u.ops)?;
        let at = match known.get(&info) {
            Some(&at) => at,
            None => {
                let len = align_up(rdata.len() as u64, 4);
                pad_abs(&mut rdata, len as usize);
                rdata.extend_from_slice(&info);
                known.insert(info, rdata_rva + len);
                rdata_rva + len
            }
        };
        put_u32(&mut pdata, (text_rva + u.begin as u64) as u32);
        put_u32(&mut pdata, (text_rva + u.end as u64) as u32);
        put_u32(&mut pdata, at as u32);
    }

    let pdata_rva = align_up(rdata_rva + rdata.len() as u64, SECTION_ALIGN);
    let pdata_len = pdata.len() as u64;
    let reloc_rva = align_up(pdata_rva + pdata_len.max(1), SECTION_ALIGN);
    let mut reloc: Vec<u8> = Vec::new();
    put_u32(&mut reloc, text_rva as u32);
    put_u32(&mut reloc, 12);
    put_u32(&mut reloc, 0); // two entries of the kind "nothing"
    let image_size = align_up(reloc_rva + reloc.len() as u64, SECTION_ALIGN);
    if image_size > i32::MAX as u64 {
        return Err("the program is larger than 2 GB".to_string());
    }

    let mut dirs = [(0u64, 0u64); 16];
    if !exe.imports.is_empty() {
        dirs[1] = imports.directory;
        dirs[12] = imports.iat;
    }
    if pdata_len > 0 {
        dirs[3] = (pdata_rva, pdata_len);
    }
    dirs[5] = (reloc_rva, reloc.len() as u64);

    let sections: [Section; SECTIONS] = [
        Section { name: b".text\0\0\0", rva: text_rva, flags: SCN_CODE, bytes: text },
        Section { name: b".rdata\0\0", rva: rdata_rva, flags: SCN_RDATA, bytes: rdata },
        Section { name: b".pdata\0\0", rva: pdata_rva, flags: SCN_RDATA, bytes: pdata },
        Section { name: b".reloc\0\0", rva: reloc_rva, flags: SCN_RELOC, bytes: reloc },
    ];
    let file_len = |s: &Section| align_up(s.bytes.len().max(1) as u64, FILE_ALIGN);
    let headers_len = align_up((PE_OFF + 24 + 240 + SECTIONS * 40) as u64, FILE_ALIGN);

    let mut img: Vec<u8> = Vec::new();
    img.extend_from_slice(&dos_stub());
    debug_assert_eq!(img.len(), PE_OFF);
    img.extend_from_slice(b"PE\0\0");
    // COFF header
    put_u16(&mut img, 0x8664); // x86-64
    put_u16(&mut img, SECTIONS as u16);
    put_u32(&mut img, 0); // no time, so that builds are reproducible
    put_u32(&mut img, 0);
    put_u32(&mut img, 0);
    put_u16(&mut img, 240); // size of the optional header
    put_u16(&mut img, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
    // Optional header
    put_u16(&mut img, 0x020B); // PE32+
    put_u16(&mut img, 0);
    put_u32(&mut img, file_len(&sections[0]) as u32);
    put_u32(&mut img, sections[1..].iter().map(file_len).sum::<u64>() as u32);
    put_u32(&mut img, 0);
    put_u32(&mut img, (text_rva + exe.entry) as u32);
    put_u32(&mut img, text_rva as u32);
    put_u64(&mut img, IMAGE_BASE);
    put_u32(&mut img, SECTION_ALIGN as u32);
    put_u32(&mut img, FILE_ALIGN as u32);
    for version in [6u16, 0, 0, 0, 6, 0] {
        put_u16(&mut img, version); // system, image, subsystem
    }
    put_u32(&mut img, 0);
    put_u32(&mut img, image_size as u32);
    put_u32(&mut img, headers_len as u32);
    put_u32(&mut img, 0); // the checksum is for drivers only
    put_u16(&mut img, match exe.subsystem {
        Subsystem::Gui => 2,
        Subsystem::Console => 3,
    });
    put_u16(&mut img, DLL_CHARACTERISTICS);
    put_u64(&mut img, STACK_RESERVE);
    put_u64(&mut img, 0x1000); // stack commit
    put_u64(&mut img, 0x10_0000); // heap reserve
    put_u64(&mut img, 0x1000); // heap commit
    put_u32(&mut img, 0);
    put_u32(&mut img, dirs.len() as u32);
    for (rva, size) in dirs {
        put_u32(&mut img, rva as u32);
        put_u32(&mut img, size as u32);
    }
    let mut file_off = headers_len;
    for s in &sections {
        img.extend_from_slice(s.name);
        put_u32(&mut img, s.bytes.len().max(1) as u32);
        put_u32(&mut img, s.rva as u32);
        put_u32(&mut img, file_len(s) as u32);
        put_u32(&mut img, file_off as u32);
        img.extend_from_slice(&[0u8; 12]);
        put_u32(&mut img, s.flags);
        file_off += file_len(s);
    }
    pad_abs(&mut img, headers_len as usize);
    for s in &sections {
        let end = img.len() as u64 + file_len(s);
        img.extend_from_slice(&s.bytes);
        pad_abs(&mut img, end as usize);
    }
    Ok(img)
}

/// The DOS header, and the program that DOS runs: it says that it needs Windows.
fn dos_stub() -> Vec<u8> {
    let mut out = vec![0u8; 64];
    out[0..2].copy_from_slice(b"MZ");
    out[2] = 0x80; // bytes in the last page
    out[4] = 1; // pages
    out[8] = 4; // header paragraphs
    out[0x0C..0x0E].copy_from_slice(&[0xFF, 0xFF]);
    out[0x10] = 0xB8; // sp
    out[0x18] = 0x40;
    out[0x3C..0x40].copy_from_slice(&(PE_OFF as u32).to_le_bytes());
    out.extend_from_slice(&[
        0x0E, 0x1F, 0xBA, 0x0E, 0x00, 0xB4, 0x09, 0xCD, 0x21, 0xB8, 0x01, 0x4C, 0xCD, 0x21,
    ]);
    out.extend_from_slice(b"This program cannot be run in DOS mode.\r\r\n$");
    out.resize(PE_OFF, 0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u16_at(b: &[u8], at: usize) -> u16 {
        u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
    }

    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    fn u64_at(b: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
    }

    fn cstr(b: &[u8]) -> &str {
        std::str::from_utf8(&b[..b.iter().position(|&c| c == 0).unwrap()]).unwrap()
    }

    /// Place the sections as the loader does.
    fn load(file: &[u8]) -> Vec<u8> {
        let opt = PE_OFF + 24;
        let mut mem = vec![0u8; u32_at(file, opt + 56) as usize];
        let headers = u32_at(file, opt + 60) as usize;
        mem[..headers].copy_from_slice(&file[..headers]);
        for i in 0..u16_at(file, PE_OFF + 6) as usize {
            let h = opt + 240 + i * 40;
            let (len, rva) = (u32_at(file, h + 8) as usize, u32_at(file, h + 12) as usize);
            let (raw, off) = (u32_at(file, h + 16) as usize, u32_at(file, h + 20) as usize);
            assert_eq!(off % FILE_ALIGN as usize, 0);
            assert_eq!(rva % SECTION_ALIGN as usize, 0);
            assert!(off + raw <= file.len());
            mem[rva..rva + len.min(raw)].copy_from_slice(&file[off..off + len.min(raw)]);
        }
        mem
    }

    fn sample(subsystem: Subsystem) -> (Vec<u8>, Vec<u64>) {
        let imports: Vec<(String, String)> = [
            ("ws2_32.dll", "recv"),
            ("kernel32.dll", "ExitProcess"),
            ("ws2_32.dll", "send"),
            ("kernel32.dll", "Sleep"),
        ]
        .iter()
        .map(|(d, s)| (d.to_string(), s.to_string()))
        .collect();
        let unwind = [
            Unwind { begin: 0, end: 16, ops: vec![(1, UnwindOp::Push(5)), (8, UnwindOp::Alloc(40))] },
            Unwind { begin: 16, end: 5000, ops: vec![(1, UnwindOp::Push(5)), (8, UnwindOp::Alloc(40))] },
        ];
        let mut seen = Vec::new();
        let exe = PeExe {
            imports: &imports,
            text_len: 5000,
            rodata_len: 13,
            entry: 16,
            unwind: &unwind,
            subsystem,
        };
        let file = build_exe(exe, |text, rodata, slots| {
            assert_eq!((text, rodata), (0x1000, 0x3000));
            seen = slots.to_vec();
            Ok((vec![0xCC; 5000], b"hello, world\0".to_vec()))
        })
        .unwrap();
        (file, seen)
    }

    #[test]
    fn headers_and_sections() {
        let (file, _) = sample(Subsystem::Console);
        assert_eq!(&file[..2], b"MZ");
        assert_eq!(u32_at(&file, 0x3C) as usize, PE_OFF);
        assert_eq!(&file[PE_OFF..PE_OFF + 4], b"PE\0\0");
        let opt = PE_OFF + 24;
        assert_eq!(u16_at(&file, opt), 0x20B);
        assert_eq!(u32_at(&file, opt + 16), 0x1010);
        assert_eq!(u16_at(&file, opt + 68), 3);
        assert_eq!(u64_at(&file, opt + 72), STACK_RESERVE);
        assert_eq!(file.len() % FILE_ALIGN as usize, 0);
        let mem = load(&file);
        assert_eq!(&mem[0x1000..0x1000 + 5000], &[0xCC; 5000]);
        assert_eq!(cstr(&mem[0x3000..]), "hello, world");
        let (gui, _) = sample(Subsystem::Gui);
        assert_eq!(u16_at(&gui, opt + 68), 2);
    }

    #[test]
    fn imports_are_grouped_by_dll() {
        let (file, slots) = sample(Subsystem::Console);
        let mem = load(&file);
        let dirs = PE_OFF + 24 + 112;
        let mut at = u32_at(&mem, dirs + 8) as usize;
        let mut found = BTreeMap::new();
        while u32_at(&mem, at + 12) != 0 {
            let dll = cstr(&mem[u32_at(&mem, at + 12) as usize..]).to_string();
            let (mut lookup, mut iat) = (u32_at(&mem, at) as usize, u32_at(&mem, at + 16) as usize);
            while u64_at(&mem, lookup) != 0 {
                assert_eq!(u64_at(&mem, lookup), u64_at(&mem, iat));
                let name = cstr(&mem[u64_at(&mem, lookup) as usize + 2..]).to_string();
                found.insert(iat as u64, format!("{dll}!{name}"));
                lookup += 8;
                iat += 8;
            }
            assert_eq!(u64_at(&mem, iat), 0);
            at += 20;
        }
        let by_slot: Vec<&str> = slots.iter().map(|s| found[s].as_str()).collect();
        assert_eq!(
            by_slot,
            ["ws2_32.dll!recv", "kernel32.dll!ExitProcess", "ws2_32.dll!send", "kernel32.dll!Sleep"]
        );
        let (iat, len) = (u32_at(&mem, dirs + 96) as u64, u32_at(&mem, dirs + 100) as u64);
        assert!(slots.iter().all(|&s| s >= iat && s < iat + len));
    }

    #[test]
    fn unwind_tables() {
        let (file, _) = sample(Subsystem::Console);
        let mem = load(&file);
        let dirs = PE_OFF + 24 + 112;
        let (at, len) = (u32_at(&mem, dirs + 24) as usize, u32_at(&mem, dirs + 28));
        assert_eq!(len, 24);
        assert_eq!((u32_at(&mem, at), u32_at(&mem, at + 4)), (0x1000, 0x1010));
        assert_eq!((u32_at(&mem, at + 12), u32_at(&mem, at + 16)), (0x1010, 0x1000 + 5000));
        // Equal prologues share one description.
        assert_eq!(u32_at(&mem, at + 8), u32_at(&mem, at + 20));
        let info = u32_at(&mem, at + 8) as usize;
        assert_eq!(&mem[info..info + 8], &[1, 8, 2, 0, 8, 0x42, 1, 0x50]);

        let ops = [
            (1, UnwindOp::Push(5)),
            (14, UnwindOp::Alloc(0x12340)),
            (23, UnwindOp::SaveXmm(6, 0x20)),
            (30, UnwindOp::Alloc(0x10_0000)),
        ];
        let info = unwind_info(&ops).unwrap();
        assert_eq!(&info[..4], &[1, 30, 8, 0]);
        let codes: Vec<u16> = (4..info.len()).step_by(2).map(|i| u16_at(&info, i)).collect();
        assert_eq!(codes, [0x111E, 0, 0x10, 0x6817, 2, 0x010E, 0x2468, 0x5001]);
        assert!(unwind_info(&[(4, UnwindOp::Alloc(12))]).is_err());
    }

    #[test]
    fn the_loader_may_move_the_image() {
        let (file, _) = sample(Subsystem::Console);
        let opt = PE_OFF + 24;
        assert_eq!(u16_at(&file, opt + 70) & 0x40, 0x40);
        let mem = load(&file);
        let (at, len) = (u32_at(&mem, opt + 112 + 40) as usize, u32_at(&mem, opt + 112 + 44));
        assert_eq!((len, u32_at(&mem, at + 4)), (12, 12));
        assert_eq!(u32_at(&mem, at + 8), 0);
    }
}
