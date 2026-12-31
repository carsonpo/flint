//! Pure-Rust POSIX `ar` static library (`.a`) archive writer supporting:
//! - BSD `__.SYMDEF SORTED` symbol table + 8-byte member alignment (macOS `ld64` / `clang` / `rustc`)
//! - SysV `/` symbol table (Linux GNU `ld` / `lld` / `gcc` / `rustc`)

/// Build a macOS/BSD static archive (`.a`) with a `__.SYMDEF SORTED` index and 8-byte-aligned
/// Mach-O object member, ready for `clang` and `rustc` without invoking `ranlib`.
///
/// `exported_syms` should be the exact Mach-O symbol names (e.g. `"_my_fn"`).
pub fn build_bsd_archive(obj_name: &str, obj_bytes: &[u8], exported_syms: &[String]) -> Vec<u8> {
    let mut syms: Vec<&str> = exported_syms.iter().map(|s| s.as_str()).collect();
    syms.sort_unstable();
    syms.dedup();

    // Build string table (padded to 8-byte multiple)
    let mut strtab = Vec::new();
    let mut str_offs = Vec::with_capacity(syms.len());
    for s in &syms {
        str_offs.push(strtab.len() as u32);
        strtab.extend_from_slice(s.as_bytes());
        strtab.push(0);
    }
    while strtab.len() % 8 != 0 {
        strtab.push(0);
    }

    // Member 1: `__.SYMDEF SORTED` using BSD `#1/20` extended name so body starts at 8 + 60 + 20 = 88 (8-aligned)
    let symdef_name = b"__.SYMDEF SORTED\0\0\0\0"; // 20 bytes
    let ranlib_bytes = syms.len() * 8;
    let symdef_payload_len = 4 + ranlib_bytes + 4 + strtab.len();
    let symdef_total_size = symdef_name.len() + symdef_payload_len;
    // Member 2 starts after: 8 (magic) + 60 (hdr) + symdef_total_size (already multiple of 8 since 88 + 4 + 8k + 4 + 8m = 8-aligned!)
    let mut symdef_pad = 0usize;
    while (8 + 60 + symdef_total_size + symdef_pad) % 8 != 0 {
        symdef_pad += 1;
    }
    let obj_member_off = (8 + 60 + symdef_total_size + symdef_pad) as u32;

    let mut out = Vec::with_capacity(obj_member_off as usize + 60 + 32 + obj_bytes.len() + 2);
    out.extend_from_slice(b"!<arch>\n");

    // Member 1 header (`__.SYMDEF SORTED`)
    write_ar_header(&mut out, "#1/20", symdef_total_size + symdef_pad);
    out.extend_from_slice(symdef_name);
    out.extend_from_slice(&(ranlib_bytes as u32).to_le_bytes());
    for off in &str_offs {
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&obj_member_off.to_le_bytes());
    }
    out.extend_from_slice(&(strtab.len() as u32).to_le_bytes());
    out.extend_from_slice(&strtab);
    out.resize(out.len() + symdef_pad, 0);
    debug_assert_eq!(out.len(), obj_member_off as usize);

    // Member 2: object file using BSD `#1/<name_len>` padded so object bytes start on an 8-byte boundary!
    // `obj_member_off` is 8-aligned, header is 60 bytes (60 % 8 == 4), so `ext_name_len % 8 == 4` makes obj_bytes 8-aligned.
    let mut ext_name = obj_name.as_bytes().to_vec();
    ext_name.push(0);
    while ext_name.len() % 8 != 4 {
        ext_name.push(0);
    }
    let ext_tag = format!("#1/{}", ext_name.len());
    write_ar_header(&mut out, &ext_tag, ext_name.len() + obj_bytes.len());
    out.extend_from_slice(&ext_name);
    debug_assert_eq!(out.len() % 8, 0);
    out.extend_from_slice(obj_bytes);
    if out.len() % 2 != 0 {
        out.push(b'\n');
    }
    out
}

/// Build a Linux/SysV static archive (`.a`) with a `/` symbol index (32-bit big-endian),
/// ready for GNU `ld`, `lld`, `gcc`, and `rustc`.
///
/// `exported_syms` should be the exact ELF64 global symbol names (e.g. `"my_fn"`).
pub fn build_sysv_archive(obj_name: &str, obj_bytes: &[u8], exported_syms: &[String]) -> Vec<u8> {
    let mut syms: Vec<&str> = exported_syms.iter().map(|s| s.as_str()).collect();
    syms.sort_unstable();
    syms.dedup();

    // Check if object name fits in 16-byte SysV field (`<name>/` <= 16 bytes)
    let inline_name = format!("{obj_name}/");
    let use_long_names = inline_name.len() > 16;
    let long_table = if use_long_names {
        let mut t = format!("{obj_name}/\n").into_bytes();
        if t.len() % 2 != 0 {
            t.push(b'\n');
        }
        Some(t)
    } else {
        None
    };

    // Build `/` symbol table body: nsyms (u32 BE) + nsyms * offset (u32 BE) + NUL-terminated names
    let mut sym_names_blob = Vec::new();
    for s in &syms {
        sym_names_blob.extend_from_slice(s.as_bytes());
        sym_names_blob.push(0);
    }
    let sym_body_len = 4 + syms.len() * 4 + sym_names_blob.len();
    let sym_padded_len = sym_body_len + (sym_body_len % 2);

    let long_member_total = long_table.as_ref().map(|t| 60 + t.len()).unwrap_or(0);
    let obj_member_off = (8 + 60 + sym_padded_len + long_member_total) as u32;

    let mut out = Vec::with_capacity(obj_member_off as usize + 60 + obj_bytes.len() + 2);
    out.extend_from_slice(b"!<arch>\n");

    // Member 1: `/` symbol table
    write_ar_header(&mut out, "/", sym_body_len);
    out.extend_from_slice(&(syms.len() as u32).to_be_bytes());
    for _ in &syms {
        out.extend_from_slice(&obj_member_off.to_be_bytes());
    }
    out.extend_from_slice(&sym_names_blob);
    if sym_body_len % 2 != 0 {
        out.push(b'\n');
    }

    // Optional Member 2: `//` long filename table
    if let Some(ref tbl) = long_table {
        write_ar_header(&mut out, "//", tbl.len());
        out.extend_from_slice(tbl);
    }

    debug_assert_eq!(out.len(), obj_member_off as usize);

    // Object member
    let member_name = if use_long_names { "/0" } else { &inline_name };
    write_ar_header(&mut out, member_name, obj_bytes.len());
    out.extend_from_slice(obj_bytes);
    if out.len() % 2 != 0 {
        out.push(b'\n');
    }
    out
}

fn write_ar_header(out: &mut Vec<u8>, name: &str, size: usize) {
    // 60-byte POSIX ar header: name(16) mtime(12) uid(6) gid(6) mode(8) size(10) fmag(2)
    let hdr = format!("{name:<16}0           0     0     100644  {size:<10}`\n");
    debug_assert_eq!(hdr.len(), 60);
    out.extend_from_slice(hdr.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bsd_and_sysv_archives_have_valid_magic_and_alignment() {
        let obj = vec![0xCF, 0xFA, 0xED, 0xFE, 1, 2, 3, 4];
        let syms = vec!["_zebra".to_string(), "_alpha".to_string()];
        let bsd = build_bsd_archive("mod.o", &obj, &syms);
        assert_eq!(&bsd[0..8], b"!<arch>\n");
        assert!(bsd.windows(16).any(|w| w == b"__.SYMDEF SORTED"));

        let sysv = build_sysv_archive("very_long_module_name_for_sysv.o", &obj, &syms);
        assert_eq!(&sysv[0..8], b"!<arch>\n");
        assert_eq!(&sysv[8..24], b"/               ");
    }
}
